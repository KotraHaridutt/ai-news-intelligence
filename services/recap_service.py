import asyncio
import json
import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser

from pydantic import BaseModel, Field
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda

from services import cache_service, errors, model_versions, observability, prompts, usage
from services import rag_service as rag
from services import schedule_store as st
from services.novelty_service import LINK_FIELDS
from services.safety import canary, facts, faithfulness, gemini, output, privacy
from services.safety.text import strip_invisible

# --- Feature 6, Section I: the weekly recap ---
# Written from the week's stored results (schedule_store.week_entries): no search, no new articles. One Gemini
# call per topic and week, and none for a week with fewer than MIN_RESULTS results. The recap's shape is in
# feature-6-plan.md §2.4b; every text in it is plain text, because the page and the email both show it.
#
# The model only writes the wording. Which results there are, their dates and their links come from the stored
# results, so a made-up story, date or link has no way into a recap:
#   - every stored result is in the recap once. One the model left out, or wrote something about that isn't in
#     the results, keeps the text the reader was shown when it was found.
#   - an id the code didn't send is ignored.
# A failure raises and saves nothing, so the scheduler can try again (later in the run, then on Monday).

MIN_RESULTS = 2                 # below this there's nothing to sum up: the recap is built by code
MAX_RESULTS = 40                # sent to the model; a normal week has 5-25. Older stories keep their stored text
# Thinking counts too (up to ~1,350 tokens on 3.6 Flash, more room for Flash-Lite: rag_service.MODEL_SETTINGS): 40 results at
# about 90 tokens each, ids included, and the summary fit in this
MAX_OUTPUT_TOKENS = 6144
# Longer than this isn't what was asked for (2-3 sentences, 1-2 sentences, a short question), as in the fact check
MAX_SUMMARY_CHARS = 1500
MAX_TEXT_CHARS = 1000
MAX_QUESTION_CHARS = 300
MAX_QUESTIONS = 3

NO_SUMMARY = "No summary: the AI couldn't check this story when it was found. Its articles are linked."
LINK_REMOVED = "[link removed]"

RECAP_PROMPT = prompts.get("recap")
RECAP_CONFIG_VERSION = prompts.version_of(json.dumps(
    {**{k: rag.ANSWER_CONFIG[k] for k in ("thinking_level", "timeout_s", "attempts", "deadline_s", "gemini_safety", "model_settings")},
     "min_results": MIN_RESULTS, "max_results": MAX_RESULTS, "max_output_tokens": MAX_OUTPUT_TOKENS,
     "max_chars": [MAX_SUMMARY_CHARS, MAX_TEXT_CHARS, MAX_QUESTION_CHARS], "max_questions": MAX_QUESTIONS}, sort_keys=True))


class DevelopmentAnswer(BaseModel):
    result_id: str = Field(description="The id of a result from that story in WEEK'S RESULTS, e.g. r4")
    text: str = Field(description="What the result reports, in 1-2 plain sentences")

class StoryAnswer(BaseModel):
    story_id: str = Field(description="The id of a story from WEEK'S RESULTS, e.g. s3")
    developments: list[DevelopmentAnswer] = Field(description="One per result id of this story, in the order listed")

class RecapAnswer(BaseModel):
    summary: str = Field(description="The week in 2-3 plain sentences, the most important development first")
    stories: list[StoryAnswer] = Field(description="One entry per story id, the most important story first")
    open_questions: list[str] = Field(description="Up to 3 short questions the results leave open; empty if none")


# Made on the first recap, not at import: a recap is written once a week, and the app starts from sleep every
# time someone visits
_models: dict = {"full": None, "fallback": None}

def _structured(model_name: str, role: str = "primary"):
    # As in fact_check_service._structured: retries around the structured model, and a reply Gemini blocked is
    # returned as it is, so it never reaches the fallback
    model = rag._chat_model(model_name, role, MAX_OUTPUT_TOKENS).with_structured_output(RecapAnswer, method="json_schema", include_raw=True)
    return rag._retrying(model | RunnableLambda(gemini.structured_raw_or_raise, name="parse_or_blocked"))

def _chat_model():
    if _models["full"] is None:
        try:
            _models["fallback"] = _structured(rag.FALLBACK_CHAT_MODEL, "fallback")
            _models["full"] = _structured(rag.CHAT_MODEL).with_fallbacks([_models["fallback"]])
        except Exception as e:
            raise errors.ai_not_configured(f"recap model not loaded: {type(e).__name__}: {e}") from e
    return rag.pick_chat_model(_models["full"], _models["fallback"])


# --- Text ---

class _Text(HTMLParser):
    """The text of our own sanitized HTML (safety/output.py). A link keeps its words, not its address."""
    INLINE = {"strong", "em", "b", "i", "code", "a"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag not in self.INLINE:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        self.handle_starttag(tag, None)

    def handle_data(self, data):
        self.parts.append(data.replace("\n", " "))

def to_text(html: str | None) -> str:
    """'<ul><li>Rates rose</li><li>Shares fell</li></ul>' -> 'Rates rose. Shares fell': one line, because neither
    the page nor the email keeps line breaks in it."""
    parser = _Text()
    parser.feed(html or "")
    parser.close()
    blocks = [b for b in (" ".join(p.split()) for p in strip_invisible("".join(parser.parts)).split("\n")) if b]
    return " ".join(b if b[-1] in ".!?:;,…\"”’)" or i == len(blocks) - 1 else f"{b}." for i, b in enumerate(blocks))


# Mail programs turn any address in a text into a link, so an address that isn't one of the week's articles is
# taken out, not only the ones written as links
_ADDRESS = re.compile(r"(?:https?://|www\.)[^\s<>\"“”‘’()\[\]]*[^\s<>\"“”‘’()\[\].,;:!?']", re.I)
_DOMAIN = re.compile(r"(?<![\w@.\-/])(?:[A-Za-z0-9-]+\.)*[A-Za-z0-9-]{2,}\.[a-z]{2,24}(?![\w@-])(?:/[^\s<>\"“”‘’()\[\]]*[^\s<>\"“”‘’()\[\].,;:!?'])?")

def without_addresses(text: str, allowed: frozenset[str], known: str | None = None) -> tuple[str, list[str]]:
    """The text without web addresses that aren't in `allowed` (output.allowed_urls), and what was taken out.
    known: the text it was written from; a bare name like "Booking.com" stays only if it's in there."""
    removed = []

    def address(m):
        url = m.group(0)
        if output.normalize_url(url if "://" in url else f"https://{url}") in allowed:
            return url
        removed.append(url)
        return LINK_REMOVED

    def domain(m):
        if output.normalize_url(f"https://{m.group(0)}") in allowed or m.group(0).lower() in known.lower():
            return m.group(0)
        removed.append(m.group(0))
        return LINK_REMOVED
    text = _ADDRESS.sub(address, text)
    return (_DOMAIN.sub(domain, text) if known is not None else text), removed


# --- The input (#65) ---

@dataclass
class Result:
    """One new story, or one set of new facts about a known story, as a check found it."""
    date: str                   # when its newest article was published: '2026-12-29'
    text: str                   # what the reader was shown, "" when no summary could be written then
    links: list[dict]
    id: str = ""                # r1, r2, ... in the order the prompt lists them

    @property
    def outlets(self) -> str:
        return ", ".join(dict.fromkeys(o for link in self.links if (o := str(link.get("source_name") or "").strip())))

@dataclass
class Story:
    id: str                     # the followed topic's own story id, the same in every check
    title: str
    results: list[Result] = field(default_factory=list)


def _date(links: list[dict], found: datetime) -> str:
    """The day the news is from. A check can find an article a day later, a catch-up up to a week later."""
    days = [d for link in links if (d := st.parse(link.get("published_at"))) is not None and d <= found]
    return (max(days) if days else found).astimezone(timezone.utc).date().isoformat()

def stories_of(entries: list[dict]) -> list[Story]:
    """The week's results by story, each story's oldest first, the stories by their first result."""
    found = [(entry, item, html, title) for entry in entries
             for kind, html, title in (("new_stories", "summary_html", "title"), ("updates", "new_facts_html", "story_title"))
             for item in entry["result"].get(kind) or []]
    allowed = output.allowed_urls(link.get("url") for _, item, _, _ in found for link in item.get("links") or [])
    stories: dict[str, Story] = {}
    for entry, item, html, title in found:
        links = [{**{f: link.get(f) for f in LINK_FIELDS}, "title": strip_invisible(str(link.get("title") or ""))}
                 for link in item.get("links") or [] if output.normalize_url(link.get("url"))]
        story = stories.setdefault(str(item.get("story_id")), Story(str(item.get("story_id")), ""))
        story.title = " ".join(strip_invisible(str(item.get(title) or "")).split()) or story.title or "Untitled"
        story.results.append(Result(_date(links, st.parse(entry["at"])), without_addresses(to_text(item.get(html)), allowed)[0], links))
    for story in stories.values():
        story.results.sort(key=lambda r: r.date)          # stable: the same day keeps the order they were found in
    ordered = sorted(stories.values(), key=lambda s: s.results[0].date)
    for n, result in enumerate((r for s in ordered for r in s.results), 1):
        result.id = f"r{n}"
    return ordered

def _to_send(stories: list[Story]) -> list[Story]:
    """The stories the model writes about: only results with a text (a headline alone would invite guessing), and at
    most MAX_RESULTS, the stories with the latest news first. Same order as `stories`."""
    readable = [replace(s, results=[r for r in s.results if r.text]) for s in stories]
    readable = [s for s in readable if s.results]
    chosen, count = set(), 0
    for story in sorted(readable, key=lambda s: s.results[-1].date, reverse=True):
        if count + len(story.results) <= MAX_RESULTS:
            chosen.add(story.id)
            count += len(story.results)
    return [s for s in readable if s.id in chosen]


# --- The prompt (#66) ---
# Stored texts go inside <week_results>. rag._as_data rewrites the other blocks' tags; this block's own tag and
# anything shaped like its header lines are rewritten the same way, so a text can't close it or add a result.
_BLOCK_TAG = re.compile(r"<\s*(/?)\s*(week_results|query)\s*>", re.I)
_HEADER = re.compile(r"\[(\s*(?:story|result)\b)", re.I)

def _as_data(text: str) -> str:
    return _HEADER.sub(r"(\1", _BLOCK_TAG.sub(lambda m: f"[{m.group(1)}{m.group(2)}]", rag._as_data(text)))

def build_messages(query: str, stories: list[Story], marker: str | None) -> list:
    lines = []
    for story in stories:
        lines.append(f"[Story {story.id}: {_as_data(story.title)}]")
        for r in story.results:
            lines.append(f"[Result {r.id} | {r.date} | {_as_data(rag._header_text(r.outlets)) or 'unknown outlet'}]\n{_as_data(r.text)}")
        lines.append("")
    prompt = rag.as_prompt("recap", RECAP_PROMPT)
    values = dict(query=rag.as_query(_as_data(query)), results="\n".join(lines).strip(), canary=marker or "")
    messages = [HumanMessage(prompt.template.format(**values))]
    return [SystemMessage(prompt.system.format(**values)), *messages] if prompt.system else messages


# --- The answer (#68) ---

def read_answer(answer: RecapAnswer, stories: list[Story]) -> dict:
    """
    What the code accepts: {"texts": {"summary", result id, "q0"...}, "order": story ids, "rejected": [...]}.
    A story or result id that wasn't sent, a result under another story, a second text for one result and a text
    over its cap are left out; "rejected" counts them for the trace.
    """
    sent = {s.id: {r.id for r in s.results} for s in stories}
    texts, order, unknown, too_long = {}, [], 0, 0

    def take(key: str, text: str, limit: int):
        nonlocal too_long
        if len(text.strip()) > limit:
            too_long += 1
        elif text.strip():
            texts[key] = text.strip()

    take("summary", answer.summary, MAX_SUMMARY_CHARS)
    for story in answer.stories:
        if story.story_id not in sent:
            unknown += 1
            continue
        if story.story_id not in order:
            order.append(story.story_id)
        for development in story.developments:
            if development.result_id not in sent[story.story_id]:
                unknown += 1
            elif development.result_id not in texts:
                take(development.result_id, development.text, MAX_TEXT_CHARS)
    for n, question in enumerate(answer.open_questions[:MAX_QUESTIONS]):
        take(f"q{n}", question, MAX_QUESTION_CHARS)
    return {"texts": texts, "order": order,
            "rejected": [f"{name}={n}" for name, n in (("unknown_ids", unknown), ("too_long", too_long)) if n]}


def _rows(stories: list[Story]) -> list[dict]:
    """The results as the sources of an answer, for the faithfulness check."""
    return [{"title": s.title, "source_name": r.outlets, "published_at": r.date, "text": r.text} for s in stories for r in s.results]

async def _ask(messages: list, run) -> RecapAnswer:
    """The one Gemini call. Raises AppError: 503 busy or daily limit, 504 too slow, 422 / 502 blocked, 502 unreadable."""
    model = _chat_model()
    try:
        answer = await asyncio.wait_for(model.ainvoke(messages, config={"run_name": "generate", "tags": ["recap"]}),
                                        rag.CHAT_DEADLINE_SECONDS)
        answer = gemini.structured_answer(answer)
        if not isinstance(answer, RecapAnswer):
            raise OutputParserException(f"expected RecapAnswer, got {type(answer).__name__}")
        return answer
    except gemini.GeminiBlocked as e:
        run.add_tags(["gemini_blocked"])
        gemini.record_block(e, where="recap")
        raise e.app_error("recap") from e
    except Exception as e:                        # a missed deadline is a TimeoutError -> 504
        if isinstance(e, TimeoutError):
            run.add_tags(["timeout"])
            # The attempt the deadline cut off would stay "pending" in LangSmith (feature 2, Section L)
            usage.forget(observability.close_open_llm_runs(rag.DEADLINE_CANCELLED))
        elif isinstance(e, OutputParserException):
            raw = getattr(e, "llm_output", None) or ""
            run.add_tags(["unreadable_answer"])
            run.add_metadata({"parse_error": str(e)[:500], "raw_reply_chars": len(raw), "raw_reply_start": raw[:1000]})
        raise errors.report_failed(e, "recap") from e


async def _by_ai(query: str, stories: list[Story]) -> dict:
    """The model's wording for these stories, checked: {"texts", "order", "notes"}."""
    marker = canary.new() if "canary" in rag.as_prompt("recap", RECAP_PROMPT).variables else None
    messages = build_messages(query, stories, marker)
    rows, prompt_text = _rows(stories), "\n".join(str(m.content) for m in messages)
    versions = {**rag.prompt_metadata("recap", RECAP_PROMPT), "config_version": RECAP_CONFIG_VERSION}
    observability.add_totals(prompt_version=versions["prompt_version"], config_version=RECAP_CONFIG_VERSION)
    async with observability.span("recap", inputs={"query": query, "stories": [s.id for s in stories]},
                                  metadata={**versions, "results": len(rows), "prompt_chars": len(prompt_text), "chat_model": rag.CHAT_MODEL,
                                            "fallback_model": rag.FALLBACK_CHAT_MODEL,
                                            **model_versions.trace_metadata(rag.CHAT_MODEL, rag.FALLBACK_CHAT_MODEL)},
                                  tags=["answer"]) as run:
        read = read_answer(await _ask(messages, run), stories)
        texts = read["texts"]
        if "summary" not in texts or not any(r.id in texts for s in stories for r in s.results):
            raise errors.empty_report("recap")

        # The canary in any text: the whole recap is withheld in enforce mode
        if marker:
            await canary.check_text("\n".join(texts.values()), marker, where="recap", prompt_type="recap")
            texts = {k: canary.strip(v, marker) for k, v in texts.items()}
        # Contact details the results don't contain: masked in enforce mode
        texts = await privacy.screen_texts(texts, prompt_text, where="recap")

        # To plain text the way every answer becomes HTML, so markdown goes and outside links are recorded
        allowed, rendered = output.allowed_urls(link["url"] for s in stories for r in s.results for link in r.links), []
        for key, text in texts.items():
            shown = output.render(text, allowed)
            texts[key], removed = without_addresses(to_text(shown.html), allowed, known=prompt_text)
            shown.outside_links += removed
            rendered.append(shown)

        # A figure, date or named source that isn't in its story's results: that result keeps its stored text. An
        # open question is dropped. The summary has no stored text to go back to: the check below puts a note on it
        unsupported = 0
        everything = facts.read_sources(rows)
        for story in stories:
            sources = facts.read_sources(_rows([story]))
            for r in story.results:
                if r.id in texts and facts.check_sentence(texts[r.id], sources):
                    del texts[r.id]
                    unsupported += 1
        for key in [k for k in texts if k.startswith("q") and facts.check_sentence(texts[k], everything)]:
            del texts[key]
            unsupported += 1

        rejected = read["rejected"] + ([f"unsupported={unsupported}"] if unsupported else [])
        written = [texts["summary"], *(texts[r.id] for s in stories for r in s.results if r.id in texts)]
        await output.record("recap", rendered, text="\n".join(written), extra=rejected)
        # The summary and the developments against the results, in one call. Not the questions: a question states
        # nothing, so "is it supported?" would be answered no
        notes = (await faithfulness.check_answer("recap", "\n\n".join(written), rows))["notes"]
        run.add_outputs({"results": len(rows), "written": len(written) - 1, "questions": sum(k.startswith("q") for k in texts),
                         "rejected": rejected})
    print(f"[INFO] RECAP: {len(rows)} results in {len(stories)} stories, {len(written) - 1} rewritten, {len(prompt_text):,} characters"
          f"{'; ' + ', '.join(rejected) if rejected else ''}")
    return {"texts": texts, "order": read["order"], "notes": notes}


def _code_summary(stories: list[Story]) -> str:
    if len(stories) == 1:
        return f'One story this week: "{stories[0].title}".'
    more = len(stories) - 3
    return "This week's stories: " + ", ".join(f'"{s.title}"' for s in stories[:3]) + (f" and {more} more." if more > 0 else ".")


async def _rating_record(query: str, now: datetime) -> dict:
    """As a check's (follow_service._rating_record): who can rate a recap within 2 hours rates the trace that wrote it."""
    trace = observability.sent_trace()
    if trace is None:
        return {"answer_id": None, "can_rate": False}
    totals, answer_id = observability.current_totals() or {}, cache_service.new_id()
    saved = await cache_service.set_answer(answer_id, {
        "query": cache_service.normalize_query(query), "view": "recap", "created_at": st.iso(now),
        **{k: totals[k] for k in ("answered_by", "prompt_version", "config_version") if k in totals}, **trace})
    return {"answer_id": answer_id if saved else None, "can_rate": saved}


# --- Writing and reading (#69) ---

async def write(watch_id: str, week: str, now: datetime | None = None) -> dict | None:
    """Writes and saves the topic's recap for an ISO week ('2027-W01'), or returns the saved one. None when the
    week had nothing. Raises AppError on failure, with nothing saved, so it can be tried again, and
    WatchStoreUnavailable when Redis fails."""
    now = now or st.utc_now()
    saved = await read(watch_id, week)
    if saved is not None:
        return saved
    entries = await st.week_entries(watch_id, week)
    stories = stories_of(entries)
    if not stories:
        return None
    query, to_send = str(entries[-1]["result"].get("query") or ""), _to_send(stories)
    if sum(len(s.results) for s in to_send) < MIN_RESULTS:
        by, made, rating = "code", {"texts": {"summary": _code_summary(stories)}, "order": [], "notes": []}, {"answer_id": None, "can_rate": False}
    else:
        by, made = "ai", await _by_ai(query, to_send)
        rating = await _rating_record(query, now)
    texts, place = made["texts"], {story_id: n for n, story_id in enumerate(made["order"])}
    recap = {
        "watch_id": watch_id, "query": query, "week": week, "created_at": st.iso(now), "by": by, "summary": texts["summary"],
        # The model's order (most important first), then what it wasn't sent or left out
        "stories": [{"title": s.title, "developments": [{"date": r.date, "text": texts.get(r.id) or r.text or NO_SUMMARY, "links": r.links}
                                                        for r in s.results]}
                    for s in sorted(stories, key=lambda s: place.get(s.id, len(place)))],
        "open_questions": [t for k, t in texts.items() if k.startswith("q")],
        **rating,
        # Only when there are some, as in a check's answer: statements not found in the results, the kind of news
        **({"answer_notes": made["notes"]} if made["notes"] else {}),
    }
    await _save(watch_id, week, recap)
    return recap


async def _save(watch_id: str, week: str, recap: dict):
    """
    Never for a topic that is gone. "Stop following" deletes the topic first and its recaps after that, so with
    the write and the check in one MULTI/EXEC there are two cases: the topic was still there, and its deletion
    comes later and takes this recap with it; or it was gone, and the recap is taken back here.
    """
    key = st.recap_key(watch_id, week)

    def build(pipe):
        pipe.set(key, json.dumps(recap), ex=st.RECAP_TTL)
        pipe.exists(cache_service.watch_key(watch_id))
    _, exists = await st._transaction("recap write", build)
    if not exists:
        await st._call("recap delete", lambda c: c.delete(key))
        raise errors.watch_not_found("the topic expired or was unfollowed while its recap was written; nothing saved")


_WEEK = re.compile(r"\d{4}-W\d{2}", re.ASCII)

async def read(watch_id: str, week: str, now: datetime | None = None) -> dict | None:
    """The saved recap, or None. Never writes one."""
    if not cache_service.is_valid_id(watch_id) or not _WEEK.fullmatch(week or ""):
        return None
    [raw] = await st._mget([st.recap_key(watch_id, week)], "recap read")
    return st._load(raw, {}, "recap") or None


async def latest(watch_id: str, now: datetime | None = None) -> tuple[bool, dict | None]:
    """(whether the topic exists, its recap of this week, else of last week, else None). Not a visit: nothing is written."""
    if not cache_service.is_valid_id(watch_id):
        return False, None
    now = now or st.utc_now()

    def build(pipe):
        pipe.exists(cache_service.watch_key(watch_id))
        for weeks in (0, 1):
            pipe.get(st.recap_key(watch_id, st.week_of(now - timedelta(weeks=weeks))))
    exists, this_week, last_week = await st._transaction("recap read", build)
    return bool(exists), (st._load(this_week, {}, "recap") or st._load(last_week, {}, "recap") or None) if exists else None
