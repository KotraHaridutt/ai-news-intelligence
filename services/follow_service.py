import asyncio
from datetime import datetime

from services import cache_service, errors, observability, schedule_store
from services import novelty_service as nov
from services.cache_service import WatchStoreUnavailable
from services.fact_check_service import run_fact_check
from services.pipeline_service import get_pipeline_data, build_time, _attach_pages
from services.rag_service import get_vectors
from services.safety import output, privacy

# --- feature 1: following a topic ---
# Follow saves what report V1 contained; Check shows only what is new since the last look.
# This module connects the pieces: answer records and watch storage (cache_service), the
# check build (pipeline_service), the what's-new decision (novelty_service) and the fact
# check (fact_check_service). server.py only adds the routes.

# A check this soon after the last one returns the stored result: no GNews or Gemini call
# (feature-1 decision #16). Both quotas are small (100 GNews requests a day, 20 chat calls on the first model).
UNREADABLE_MAX = 100          # addresses of listed but unreadable articles kept per topic
REUSE_MINUTES = 30

# One check per followed topic at a time; a second request joins the first
_checks_inflight: dict[str, asyncio.Task] = {}
# Which trace started each running check: a request that joins it links to that trace (feature 2, #24)
_checks_started_by: dict[str, dict | None] = {}
# Who asked for each running check: "manual" (the button), "auto" (the scheduler) or "catch_up" (feature 6)
_checks_source: dict[str, str] = {}

RETRY_MESSAGE = "Couldn't check the new articles on stories you've seen. Check again to retry."
# Gemini's filter blocked the fact check (feature 3 #48): new stories are listed without a summary,
# and the articles on stories you've seen are tried again on the next check
BLOCKED_MESSAGE = ("The AI service declined to summarise these articles, so new stories are listed without a summary. "
                   "New articles on stories you've seen will be checked again next time.")
# The same two for a catch-up (feature 6): no later check searches its day, so neither may promise another try
CATCH_UP_RETRY_MESSAGE = "Some articles on stories you've seen couldn't be checked this time."
CATCH_UP_BLOCKED_MESSAGE = "The AI service declined to summarise these articles, so new stories are listed without a summary."


def _minutes_between(earlier: str, later: str) -> float:
    a = datetime.fromisoformat(earlier.replace("Z", "+00:00"))
    b = datetime.fromisoformat(later.replace("Z", "+00:00"))
    return (b - a).total_seconds() / 60


# --- Follow ---

async def follow(query: str, answer_ids: dict) -> dict:
    """
    Saves report V1 as a followed topic. answer_ids: {"report": id, "timeline": id?,
    "contradictions": id?}, the answers the page is showing. Their text becomes "already
    told" and the article list they were written from becomes the known stories and seen
    URLs. No GNews call and no chat call: everything comes from what the report already built.
    Raises AppError: 503 no Redis, 409 report too old / not followable.
    """
    search_query = " ".join(query.split())
    key = cache_service.normalize_query(query)
    try:
        cache_service.require_watch_store()
    except WatchStoreUnavailable as e:
        raise errors.follow_unavailable(str(e)) from e

    answer_ids = {view: aid for view, aid in (answer_ids or {}).items() if aid}
    report_id = answer_ids.get("report")
    if not cache_service.is_valid_id(report_id):
        raise errors.report_not_followable(f"no valid report answer id for '{key}': {report_id!r}")
    # Strict reads: if Redis fails here, the answer is 503 "unavailable", never a wrong
    # "your report is too old" (found in the live run: a failed read looked like an expired report)
    try:
        records = await cache_service.get_answers(list(answer_ids.values()), strict=True)
        entry = await cache_service.get_articles(key, strict=True)
    except WatchStoreUnavailable as e:
        raise errors.follow_unavailable(str(e)) from e

    report = records.get(report_id)
    if report is None:
        raise errors.report_too_old(f"report answer {report_id} for '{key}' expired or unknown")
    for view, aid in answer_ids.items():
        record = records.get(aid)
        if record is not None and (record.get("query") != key or record.get("view") != view):
            raise errors.report_not_followable(
                f"answer {aid} is the {record.get('view')} of '{record.get('query')}', not the {view} of '{key}'")

    # The article list must be the one the report was written from (Section B: built_at)
    if entry is None or not entry.get("built_at") or entry["built_at"] != report.get("built_at"):
        raise errors.report_too_old(
            f"article list for '{key}': {'missing' if entry is None else entry.get('built_at')}, report built_at {report.get('built_at')}")

    articles = entry.get("articles", [])
    with_text = await _attach_pages(articles) if articles else []
    try:
        vectors = await get_vectors([a["full_text"] for a in with_text]) if with_text else []
    except Exception as e:
        raise errors.analysis_failed(e) from e

    told = [{"at": r["created_at"], "kind": r["view"], "text": r["text"]}
            for r in (records.get(aid) for aid in answer_ids.values()) if r is not None and r.get("text")]
    now = build_time()
    with observability.span("novelty.baseline", inputs={"articles": len(with_text), "told": [t["kind"] for t in told]}) as run:
        snapshot = nov.baseline(search_query, with_text, vectors, told, entry["built_at"], now)
        run.add_outputs({"stories": len(snapshot["stories"]), "seen_urls": len(snapshot["seen_urls"])})
    # Articles whose page can't be read any more have no vector, so they can't be a story,
    # but they were in V1's build: seen all the same
    snapshot["seen_urls"] = nov._add_unique(snapshot["seen_urls"], [a["url"] for a in articles])[-nov.MAX_SEEN_URLS:]

    watch_id = cache_service.new_id()
    try:
        await cache_service.set_watch(watch_id, snapshot)
        # On the scheduler's list, with an empty history (feature 6 #11)
        await schedule_store.visit([watch_id], force=True)
    except WatchStoreUnavailable as e:
        raise errors.follow_unavailable(str(e)) from e
    print(f"[INFO] FOLLOW '{key}' as {watch_id}: {len(snapshot['stories'])} stories, "
          f"{len(snapshot['seen_urls'])} seen URLs, told {', '.join(t['kind'] for t in snapshot['told'])}")
    return {"watch_id": watch_id, "query": search_query, "created_at": now, "stories": len(snapshot["stories"])}


# --- Reading and stopping ---

async def _load(watch_id: str) -> dict:
    try:
        snapshot = await cache_service.get_watch(watch_id)
    except WatchStoreUnavailable as e:
        raise errors.follow_unavailable(str(e)) from e
    if snapshot is None:
        raise errors.watch_not_found(f"watch {watch_id!r} unknown, expired or malformed")
    return snapshot

async def _visited(watch_id: str):
    """
    The reader opened or checked this topic (feature 6 #9, #11): it lives 30 more days and stays on the
    scheduler's list. An unknown id is left to _load, which has the message for it.
    """
    try:
        await schedule_store.visit([watch_id])
    except WatchStoreUnavailable as e:
        raise errors.follow_unavailable(str(e)) from e

async def story_log(watch_id: str) -> dict:
    snapshot = await _load(watch_id)
    await _visited(watch_id)
    return {
        "watch_id": watch_id,
        "query": snapshot["query"],
        "created_at": snapshot["created_at"],
        "last_checked_at": snapshot["last_checked_at"],
        "checks": snapshot.get("checks", 0),
        "stories": nov.story_log(snapshot),
        "last_result": snapshot.get("last_result"),
    }

async def unfollow(watch_id: str) -> dict:
    try:
        await cache_service.delete_watch(watch_id)
        # Its history, badge, recaps and place on the scheduler's list. After the topic itself, so a check
        # running right now can't save anything more (save_check needs the topic to exist)
        await schedule_store.forget(watch_id)
    except WatchStoreUnavailable as e:
        raise errors.follow_unavailable(str(e)) from e
    return {"watch_id": watch_id, "deleted": True}


# --- Check ---

async def check(watch_id: str, source: str = "manual", window: dict | None = None) -> dict:
    """
    "Check for updates". Each story's text becomes HTML through the output guard (feature 3 I), with
    only that story's own articles as links. One check per followed topic at a time; a second request
    gets the first one's result.

    source (feature 6 #10): "manual" is the reader's button. It counts as a visit, and its answer also has
    "unread": the stored results the reader hasn't seen, so "Nothing new" never hides this morning's news
    (#12). "auto" (the scheduler) and "catch_up" (its search of a past `window`) always search, count as no
    visit, and leave their result unread.
    """
    if source == "manual":
        await _visited(watch_id)
    async with observability.span("check", inputs={"watch": observability.short_hash(watch_id)}) as run:
        run.add_metadata({"source": source})
        task = _checks_inflight.get(watch_id)
        while task is not None and (_checks_source.get(watch_id) == "catch_up") != (source == "catch_up"):
            # A catch-up searches other days than a check, so neither can use the other's result: wait, then run
            await asyncio.wait([task])
            task = _checks_inflight.get(watch_id)
        if task is None:
            # Created inside this span, so the check's own spans are traced under this request
            task = asyncio.create_task(_check(watch_id, source, window))
            _checks_inflight[watch_id] = task
            _checks_source[watch_id] = source
            _checks_started_by[watch_id] = observability.current_trace()
            task.add_done_callback(lambda t: _on_check_done(watch_id, t))
        else:
            print(f"[INFO] Joining the check already running for {watch_id}")
            started = _checks_started_by.get(watch_id) or {}
            run.add_tags(["joined_running_check"])
            run.add_metadata({"joined": True, "check_trace_id": started.get("trace_id"), "check_ref": started.get("ref")})
        result = await asyncio.shield(task)
        run.add_outputs({key: len(result[key]) for key in ("new_stories", "updates", "hidden_repeats", "unreadable")}
                        | {"nothing_new": result["nothing_new"], "reused": result["reused"]})
        return {**result, **await _unread_besides(watch_id, result)} if source == "manual" else result

async def _unread_besides(watch_id: str, result: dict) -> dict:
    """
    "unread": the stored results the reader hasn't seen, besides the one this answer already shows;
    "entry_id": which entry that one is (None when it had nothing new). The check itself is saved by now,
    so a failed read doesn't fail it: unread is then None, and the page says it couldn't be loaded.
    """
    try:
        entries = await schedule_store.history(watch_id)
    except WatchStoreUnavailable as e:
        print(f"[WARN] CHECK {watch_id}: unread results couldn't be read: {e}")
        return {"unread": None, "entry_id": None}
    shown = next((e["id"] for e in entries if e["result"].get("checked_at") == result["checked_at"]), None)
    return {"unread": [e for e in entries if e["unread"] and e["id"] != shown], "entry_id": shown}

def _on_check_done(watch_id, task):
    if _checks_inflight.get(watch_id) is task:
        del _checks_inflight[watch_id]
        _checks_started_by.pop(watch_id, None)
        _checks_source.pop(watch_id, None)
    if not task.cancelled():
        task.exception()


def _stories_to_judge(snapshot, articles, classified) -> list[dict]:
    titles = {s["id"]: s["title"] for s in snapshot["stories"]}
    stories = [{"id": n["key"], "kind": "new",
                "related_to": {"id": n["related_to"], "title": titles.get(n["related_to"])} if n["related_to"] else None,
                "articles": [articles[i] for i in n["judge"]]} for n in classified["new"]]
    stories += [{"id": u["story_id"], "kind": "update", "title": titles.get(u["story_id"]),
                 "articles": [articles[i] for i in u["judge"]]} for u in classified["updates"]]
    return stories


async def _rating_record(query: str, now: str) -> dict:
    """
    The check's update can be rated like the three views (feature 2, Section J): it gets an
    answer record of its own ("update", no text: it's never "already told" on Follow), holding
    the trace that wrote it. A reused result keeps its id, so a rating goes to the check that ran.
    """
    trace = observability.sent_trace()
    if trace is None:
        return {"answer_id": None, "can_rate": False}
    answer_id = cache_service.new_id()
    saved = await cache_service.set_answer(answer_id, {"query": cache_service.normalize_query(query), "view": "update",
                                                       "created_at": now, **trace})
    return {"answer_id": answer_id if saved else None, "can_rate": saved}


def _response(watch_id, snapshot, merged, data, articles, classified, result, ids, rendered, now, catch_up=False) -> dict:
    """The check's answer for the page: what's new, what was hidden as a repeat, what couldn't be read.
    rendered: collects each text's output.Rendered, for the check's one output event."""
    outcomes, texts = result["outcomes"], result["texts"]
    stories = {s["id"]: s for s in merged["stories"]}
    links = lambda idxs: [nov.link(articles[i]) for i in nov._by_relevance(articles, idxs)]

    def render(text, idxs):
        # Links only to this story's articles (feature 3 #67), as listed and as read after a redirect
        allowed = output.allowed_urls(u for i in idxs for u in (articles[i].get("url"), articles[i].get("final_url")))
        rendered.append(output.render(text, allowed))
        return rendered[-1].html

    new_stories, updates, hidden = [], [], []
    for item in classified["new"]:
        outcome = outcomes.get(item["key"], nov.UNJUDGED)
        if outcome == nov.NOTHING_NEW:
            hidden += links(item["articles"])
            continue
        story = stories[ids[item["key"]]]
        related = item["related_to"]
        new_stories.append({
            "story_id": story["id"],
            "title": story["title"],
            "outlets": story["outlets"],
            "articles": len(item["articles"]),
            "summary_html": render(texts[item["key"]], item["articles"]) if outcome == nov.SHOWN else None,
            "related_to": {"id": related, "title": stories[related]["title"]} if related in stories else None,
            "links": links(item["articles"]),
        })
    retry = False
    for item in classified["updates"]:
        outcome = outcomes.get(item["story_id"], nov.UNJUDGED)
        if outcome == nov.NOTHING_NEW:
            hidden += links(item["articles"])
        elif outcome == nov.UNJUDGED:
            retry = True                      # not shown, not marked seen: the next check tries again
        else:
            story = stories[item["story_id"]]
            updates.append({
                "story_id": story["id"],
                "story_title": story["title"],
                "first_seen": story["first_seen"],
                "new_facts_html": render(texts[item["story_id"]], item["articles"]),
                "links": links(item["articles"]),
            })

    window, seen = data["window"], {*snapshot["seen_urls"], *snapshot.get("unreadable_urls", [])}
    blocked_message, retry_message = (CATCH_UP_BLOCKED_MESSAGE, CATCH_UP_RETRY_MESSAGE) if catch_up else (BLOCKED_MESSAGE, RETRY_MESSAGE)
    return {
        "watch_id": watch_id,
        "query": snapshot["query"],
        "checked_at": now,
        "previous_check": snapshot["last_checked_at"],
        "window": {"from": window["from"], "to_approx": window["to_approx"], "gap_not_covered": window.get("gap_not_covered")},
        "articles_found": data["articles_found"],
        "new_stories": new_stories,
        "updates": updates,
        "hidden_repeats": hidden,
        "unreadable": [{k: a.get(k) for k in nov.LINK_FIELDS} for a in data["unreadable"] if a.get("url") not in seen],
        "nothing_new": not new_stories and not updates,
        "message": blocked_message if result.get("blocked") else retry_message if retry else None,
        # Statements that don't match the excerpts, the kind of news (feature 3 J #80a; enforce only)
        **({"answer_notes": result["notes"]} if result.get("notes") else {}),
        "reused": False,
    }


def _search_total(data: dict) -> dict | None:
    """How many articles GNews had for this check's window, when the build says so (feature 6 H): the
    catch-up search picks the week's busiest day from these."""
    if data.get("total_articles") is None:
        return None
    return {"from": data["window"]["from"], "to": data["window"]["to_approx"], "total": data["total_articles"]}


async def _check(watch_id: str, source: str = "manual", window: dict | None = None) -> dict:
    snapshot = await _load(watch_id)
    now = build_time()

    last = snapshot.get("last_result")
    # Only for the reader's button: the scheduler has its own marks for what was already done
    if source == "manual" and last and _minutes_between(snapshot["last_checked_at"], now) < REUSE_MINUTES:
        observability.add_tags("reused_result")
        print(f"[INFO] CHECK {watch_id}: last check {snapshot['last_checked_at']} is under {REUSE_MINUTES} min old, its result reused")
        return {**last, "reused": True}

    # GNews and Gemini errors (AppError) go straight to the page; nothing is saved
    data = await get_pipeline_data(snapshot["query"], since=snapshot["last_fetch_at"], **({"window": window} if window else {}))
    articles, vectors = data["articles"], data["article_vectors"]
    with observability.span("novelty.classify", inputs={"articles": len(articles), "known_stories": len(snapshot["stories"]),
                                                       "seen_urls": len(snapshot["seen_urls"])}) as run:
        classified = nov.classify(snapshot, articles, vectors)
        # Each article's decision and distance: the numbers the thresholds were tuned on
        run.add_outputs({"seen": len(classified["seen"]), "updates": len(classified["updates"]), "new": len(classified["new"]),
                         "related": sum(1 for n in classified["new"] if n["related_to"]),
                         "decisions": [{k: d[k] for k in ("outcome", "story_id", "distance")} for d in classified["decisions"]]})
    stories = _stories_to_judge(snapshot, articles, classified)
    known = [{"id": s["id"], "title": s["title"]} for s in snapshot["stories"]]
    result = await run_fact_check(snapshot["query"], stories, known, snapshot["told"])

    ids, rendered = {}, []
    with observability.span("novelty.merge", inputs={"stories_judged": len(stories)}) as run:
        merged = nov.merge(snapshot, articles, vectors, classified, result["outcomes"], result["texts"],
                           data["built_at"] or now, now, ids_out=ids)
        response = _response(watch_id, snapshot, merged, data, articles, classified, result, ids, rendered, now, catch_up=source == "catch_up")
        run.add_outputs({"new_stories": len(response["new_stories"]), "updates": len(response["updates"]),
                         "hidden_repeats": len(response["hidden_repeats"]), "unreadable": len(response["unreadable"]),
                         "known_stories_after": len(merged["stories"])})
    # The check's texts on the trace (feature 3 I): outside links or images, and fact-check entries the
    # code didn't accept (#71). Only when the fact check wrote something.
    if rendered or result.get("rejected"):
        await output.record("update", rendered, text="\n".join(result["texts"].values()), extra=result.get("rejected") or [])
    response.update(await _rating_record(snapshot["query"], now))
    # Listed once: a catch-up searches the same day again. Not "seen", so a page that can be read then is still news
    merged["unreadable_urls"] = [*snapshot.get("unreadable_urls", []), *(a["url"] for a in response["unreadable"] if a.get("url"))][-UNREADABLE_MAX:]
    if source == "catch_up":
        # It searched days that are over. Moving "searched up to here" would make the next check skip
        # the newest articles, and its result isn't the answer to "what's new since my last check"
        merged.update({key: snapshot[key] for key in ("last_fetch_at", "last_checked_at")})
    else:
        merged["last_result"] = response

    # Saved before anything is shown: a result that isn't saved would be "new" again next time. The result
    # goes into the history in the same write that marks its articles as seen (feature 6 #8)
    try:
        saved = await schedule_store.save_check(watch_id, merged, response, source, now=schedule_store.parse(now),
                                                total=None if source == "catch_up" else _search_total(data))
    except WatchStoreUnavailable as e:
        raise errors.check_not_saved(str(e)) from e
    if saved is None:
        raise errors.watch_not_found(f"watch {watch_id!r} expired or was unfollowed during a {source} check; nothing saved")

    decisions = ", ".join(f"{d['outcome']}{'' if d['distance'] is None else ' %.3f' % d['distance']}" for d in classified["decisions"])
    print(f"[INFO] CHECK ({source}) {watch_id} '{privacy.for_log(snapshot['query'])}' from {data['window']['from']}: {data['articles_found']} found, "
          f"{len(articles)} readable; {len(response['new_stories'])} new, {len(response['updates'])} updates, "
          f"{len(response['hidden_repeats'])} hidden repeats, {len(response['unreadable'])} unreadable [{decisions}]")
    return response
