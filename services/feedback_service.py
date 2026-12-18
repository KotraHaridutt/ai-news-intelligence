import asyncio
import uuid

from services import cache_service, errors, observability
from services.cache_service import WatchStoreUnavailable
from services.safety import input_rails, privacy, settings

# --- A reader's 👍 / 👎 on an answer (feature 2, Section J) ---
# The page sends the answer_id it already has (never a trace id). The answer's record in Redis
# says which trace wrote it (#68), and the rating goes on that trace as feedback "user_rating":
# 1 for 👍, 0 for 👎, so its average on a dashboard is the share of 👍. A 👎 also puts the
# trace in the review queue (#71). Every failure has its own status and message (#69).

RATING_KEY = "user_rating"
MAX_COMMENT = 1000
SAVE_TIMEOUT_SECONDS = 15
SAVE_ATTEMPTS = 2
# One rating per answer: the feedback id comes from the answer id, and LangSmith overwrites a
# feedback created again with the same id (checked live in Section J), so a second click updates
# the first. uuid5 is a one-way hash: the answer id can't be read back from it.
_NAMESPACE = uuid.UUID("5f0c1d0e-7a51-4c55-9d1e-6a1f3b2c4d5e")


def feedback_id(answer_id: str) -> uuid.UUID:
    return uuid.uuid5(_NAMESPACE, f"{answer_id}:{RATING_KEY}")


def _save(client, record: dict, answer_id: str, score: int, comment: str | None) -> bool:
    """Blocking (runs in a thread). Saves the rating; a 👎 also goes to the review queue. Returns whether it was queued."""
    client.create_feedback(trace_id=record["trace_id"], key=RATING_KEY, score=1 if score == 1 else 0, comment=comment,
                           feedback_id=feedback_id(answer_id), session_id=observability.project_id(record.get("project")),
                           source_info={"view": record.get("view")},
                           # Not upgraded to paid retention: reviewed examples are kept in the datasets (F) instead
                           extend_trace_retention=False, stop_after_attempt=SAVE_ATTEMPTS)
    if score != -1:
        return False
    # The rating is saved; the queue is a convenience, so its failure doesn't fail the request.
    # The run's full key (id, project, start time): a bare id is deprecated by the SDK after 2027-01-31.
    try:
        project = observability.project_id(record.get("project"))
        if not project or not record.get("trace_start"):
            raise ValueError("the answer's record has no project or start time")
        client.add_runs_to_annotation_queue(observability.review_queue_id(), runs=[
            {"run_id": record["trace_id"], "session_id": project, "start_time": record["trace_start"]}])
        return True
    except Exception as e:
        print(f"[WARN] 👎 saved, but its trace couldn't be added to the review queue: {type(e).__name__}: {e}")
        return False


async def rate(answer_id: str, score: int, comment: str | None) -> dict:
    """Raises AppError: 422 bad rating / comment too long, 404 expired, 409 not collected, 503 store / LangSmith."""
    if score not in (1, -1):
        raise errors.rating_invalid(f"score {score!r}")
    # One line, without hidden characters (feature 3 #22); checked by Clef below, never refused for it
    comment = input_rails.clean_comment(comment)
    if comment and len(comment) > MAX_COMMENT:
        raise errors.comment_too_long(MAX_COMMENT, f"comment of {len(comment)} characters")
    if not cache_service.is_valid_id(answer_id):
        raise errors.rating_expired("malformed answer id")
    # Strict read: Redis down is "can't save right now", never a wrong "this answer expired"
    try:
        records = await cache_service.get_answers([answer_id], strict=True)
    except WatchStoreUnavailable as e:
        raise errors.rating_store_unavailable(str(e)) from e
    record = records.get(answer_id)
    if record is None:
        raise errors.rating_expired(f"answer {answer_id} expired or unknown")
    if not record.get("trace_id"):
        raise errors.rating_not_collected(f"answer {answer_id} ({record.get('view')}) has no trace")
    client = observability.client()
    if client is None:
        raise errors.ratings_off(f"tracing is off: {observability.status.get('reason')}")

    rated_ref = record["trace_id"].replace("-", "")[-8:]
    observability.annotate(rated_view=record.get("view"), rated_ref=rated_ref, rating=score, comment=bool(comment))
    # Feature 3 H: emails, phone numbers and the like are tagged before Clef reads the comment or
    # LangSmith keeps it (#59). A private person's name (#64) is judged by Clef: in enforce mode the
    # save waits for it, so the name is gone before the comment is saved; otherwise it runs alongside.
    comment = await privacy.screen_comment(comment)
    names = None
    if settings.mode("names") == "enforce":
        comment = await privacy.screen_names(comment)
    else:
        names = privacy.screen_names(comment)
    try:
        # The comment's checks (#27 injection, #64 names; monitor) run while LangSmith saves, so the rating doesn't wait
        queued, *_ = await asyncio.gather(
            asyncio.wait_for(asyncio.to_thread(_save, client, record, answer_id, score, comment), SAVE_TIMEOUT_SECONDS),
            input_rails.check_comment(comment), *([names] if names is not None else []))
    except asyncio.TimeoutError as e:
        raise errors.rating_not_saved(f"LangSmith didn't answer in {SAVE_TIMEOUT_SECONDS}s") from e
    except Exception as e:
        raise errors.rating_not_saved(f"create_feedback failed: {type(e).__name__}: {e}") from e
    print(f"[INFO] RATING {'👍' if score == 1 else '👎'} on {record.get('view')} {rated_ref}"
          f"{' with a comment' if comment else ''}{', queued for review' if queued else ''}")
    observability.annotate(queued_for_review=queued)
    return {"saved": True, "score": score}


# --- "Wrongly refused?" (feature 3, Section Q #123) ---
# A safety refusal's error response carries a random report_id when its trace was sent to LangSmith
# (server.refusal_report_id). One click puts feedback "wrongly_refused" = 1 on that trace and the trace
# in the review queue (#115), so false alarms are reported by the people who hit them. Like a rating,
# the page only ever holds the random id; the feedback id comes from it, so a second click overwrites.
REFUSAL_KEY = "wrongly_refused"


def _save_report(client, record: dict, report_id: str) -> bool:
    """Blocking (runs in a thread). Saves the report; returns whether the trace was queued for review."""
    project = observability.project_id(record.get("project"))
    client.create_feedback(trace_id=record["trace_id"], key=REFUSAL_KEY, score=1,
                           feedback_id=uuid.uuid5(_NAMESPACE, f"{report_id}:{REFUSAL_KEY}"), session_id=project,
                           source_info={"kind": record.get("kind"), "status": record.get("status")},
                           extend_trace_retention=False, stop_after_attempt=SAVE_ATTEMPTS)
    try:
        if not project or not record.get("trace_start"):
            raise ValueError("the refusal's record has no project or start time")
        client.add_runs_to_annotation_queue(observability.review_queue_id(), runs=[
            {"run_id": record["trace_id"], "session_id": project, "start_time": record["trace_start"]}])
        return True
    except Exception as e:
        print(f"[WARN] Refusal report saved, but its trace couldn't be added to the review queue: {type(e).__name__}: {e}")
        return False


async def report_refusal(report_id: str) -> dict:
    """Raises AppError: 404 unknown or expired, 503 store / LangSmith / tracing off."""
    if not cache_service.is_valid_id(report_id):
        raise errors.report_expired("malformed report id")
    try:
        record = await cache_service.get_refusal(report_id)
    except WatchStoreUnavailable as e:
        raise errors.report_store_unavailable(str(e)) from e
    if record is None or not record.get("trace_id"):
        raise errors.report_expired("report id expired or unknown")
    client = observability.client()
    if client is None:
        raise errors.reports_off(f"tracing is off: {observability.status.get('reason')}")
    ref = record["trace_id"].replace("-", "")[-8:]
    observability.annotate(reported_kind=record.get("kind"), reported_ref=ref)
    try:
        queued = await asyncio.wait_for(asyncio.to_thread(_save_report, client, record, report_id), SAVE_TIMEOUT_SECONDS)
    except asyncio.TimeoutError as e:
        raise errors.report_not_saved(f"LangSmith didn't answer in {SAVE_TIMEOUT_SECONDS}s") from e
    except Exception as e:
        raise errors.report_not_saved(f"create_feedback failed: {type(e).__name__}: {e}") from e
    print(f"[INFO] REFUSAL REPORTED as wrong: {record.get('kind')} {ref}{', queued for review' if queued else ''}")
    observability.annotate(queued_for_review=queued)
    return {"saved": True}
