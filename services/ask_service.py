import asyncio
import os
from dataclasses import dataclass

from services import (ask_checks, ask_citations, ask_guard, ask_search, ask_store, ask_writer, cache_service, errors,
                      observability, pipeline_service)
from services.ask_types import ANSWERED, Asked, CheckedAnswer, Turn, Written
from services.cache_service import WatchStoreUnavailable

# --- Questions about a report (feature 7): the order of the steps ---
# The reader asks under a report, and the answer comes only from that report's articles:
#
#   1. the report       its answer record says which topic and which build; its articles are read from Redis.
#                       Expired or built again since -> 409 "analyze again". Never a news search, never a scrape.
#   2. the question     cleaned and checked (ask_guard), while the index is built
#   3. the excerpts     ask_search
#   4. the answer       ask_writer: one Flash-Lite call
#   5. the checks       ask_guard.check_answer, then every claim against its own excerpts (ask_citations)
#   6. the conversation saved for the next question (ask_store)
#
# Each step is its own module, and what they pass on is in ask_types. Every failure is an AppError with its own
# message. Off until ASK_MODE=on: the page shows no box and the route answers 404.

MODES = ("off", "on")
REPORT_VIEWS = ("report", "timeline", "contradictions")

RESTARTED_NOTE = "The earlier questions had expired, so this one was answered on its own."


def _mode_from(environ) -> str:
    raw = (environ.get("ASK_MODE") or "").strip().lower()
    if raw and raw not in MODES:
        print(f"[WARN] ASK_MODE={raw!r} isn't one of {', '.join(MODES)}; using off.")
    return raw if raw in MODES else "off"


_mode = _mode_from(os.environ)


def mode() -> str:
    return _mode


@dataclass(frozen=True)
class _Report:
    query: str
    built_at: str


async def _report(answer_id: str) -> _Report:
    """Which report the question is about, from the answer on the page. Raises 409 when it's gone."""
    try:
        record = (await cache_service.get_answers([answer_id], strict=True)).get(answer_id)
    except WatchStoreUnavailable as e:
        raise errors.questions_unavailable(str(e)) from e
    if record is None or record.get("view") not in REPORT_VIEWS or not record.get("query") or not record.get("built_at"):
        raise errors.report_expired_for_questions("ask: answer id unknown, expired, malformed or not a report's")
    return _Report(record["query"], record["built_at"])


async def _index(report: _Report):
    """The report's search index, rebuilt from the cached articles."""
    try:
        data = await pipeline_service.cached_report(report.query, report.built_at)
    except WatchStoreUnavailable as e:
        raise errors.questions_unavailable(str(e)) from e
    if data is None:
        raise errors.report_expired_for_questions("ask: the report's article list expired or was built again")
    return data["vector_store"]


async def _load(conversation_id: str | None, report: _Report):
    try:
        return await ask_store.load(conversation_id, report.query, report.built_at)
    except WatchStoreUnavailable as e:
        raise errors.questions_unavailable(str(e)) from e


async def _question_and_index(question: str, report: _Report):
    """The two slow parts that don't need each other. A refused question doesn't wait for the index."""
    index = asyncio.create_task(_index(report))
    try:
        checked = await ask_guard.check_question(question)
    except BaseException:
        index.cancel()
        await asyncio.gather(index, return_exceptions=True)
        raise
    return checked, await index


def plain_text(claims, missing: str | None) -> str:
    """The answer as one text: for the next prompt, the answer's record and the evals."""
    return " ".join(part.strip() for part in (*(c.text for c in claims), missing or "") if part and part.strip())


def _shown(question, written: Written, checked: CheckedAnswer, conversation_id: str | None, notes: list[str]) -> dict:
    """The response. Every text in it is plain text: the page sets it as text, never as HTML."""
    return {
        "conversation_id": conversation_id,           # None: it couldn't be saved, the next question stands alone
        "question": question.text,
        "answered": written.answered,
        "claims": [{"text": c.text, "supported": c.supported, "sources": list(c.sources)} for c in checked.claims],
        "missing": written.missing,
        "sources": [{"number": s.number, "url": s.url, "title": s.title, "source_name": s.outlet,
                     "published_at": s.published_at} for s in checked.sources],
        "notes": notes,
    }


async def ask(answer_id: str, question: str, conversation_id: str | None = None) -> Asked:
    if mode() != "on":
        raise errors.not_found("ask: ASK_MODE isn't on")
    report = await _report(answer_id)
    conversation = await _load(conversation_id, report)
    checked_question, store = await _question_and_index(question, report)

    last = conversation.turns[-1] if conversation.turns else None
    excerpts = await ask_search.find(checked_question.text, last.full_question if last else None, store)
    if not excerpts:
        raise errors.report_expired_for_questions("ask: no excerpt found in the report's articles")
    written = await ask_writer.write(checked_question.text, report.query, excerpts, conversation.turns)
    if written.answered not in ANSWERED:
        raise errors.empty_report("ask")
    written = await ask_guard.check_answer(written, excerpts)

    if written.answered == "no":
        checked = CheckedAnswer((), ())
    else:
        checked = await ask_citations.check(written, excerpts)
        if not checked.claims:                        # "yes" without one usable claim is no answer
            raise errors.empty_report("ask")
    ask_checks.record(written, checked, excerpts)

    text = plain_text(checked.claims, written.missing)
    saved_id = await ask_store.save(conversation, report.query, report.built_at, Turn(
        question=checked_question.text, full_question=written.full_question or checked_question.text, answer=text,
        answered=written.answered, at=pipeline_service.build_time()))
    observability.annotate(answered=written.answered, turn=len(conversation.turns) + 1, claims=len(checked.claims),
                           claims_marked=sum(not c.supported for c in checked.claims), restarted=conversation.restarted)
    notes = [note for note in (checked_question.notice, RESTARTED_NOTE if conversation.restarted else None, *checked.notes) if note]
    return Asked(shown=_shown(checked_question, written, checked, saved_id, notes), query=report.query, text=text,
                 built_at=report.built_at)
