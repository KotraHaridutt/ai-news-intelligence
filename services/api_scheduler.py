import hmac
import os

from fastapi import APIRouter, Request

from services import errors, schedule_store, scheduler_service
from services.cache_service import WatchStoreUnavailable

# --- Feature 6, Section C: the scheduler's routes, /api/internal/scheduler/* ---
# For the timer (Section D) only. server.py includes this router. Neither route is a visitor's request
# (safety/limits.INTERNAL): no per-visitor limits, but an address with 5 wrong tokens in a minute has to wait.
# The routes themselves aren't traced; each topic that had work done has its own trace (scheduler_service).

router = APIRouter(prefix="/api/internal/scheduler", include_in_schema=False)


def authorize(request: Request):
    """
    Authorization: Bearer <SCHEDULER_TOKEN>. Without a token on the server (or with one short enough to guess)
    the feature is off, and the answer is the same 404 as for an address that doesn't exist. Read on each
    request, and compared in constant time, so the time an answer takes says nothing about the token.
    """
    token = schedule_store.scheduler_token()
    if not token:
        raise errors.not_found(f"SCHEDULER_TOKEN is shorter than {schedule_store.MIN_TOKEN_LENGTH} characters: the scheduler is off"
                               if os.getenv("SCHEDULER_TOKEN", "").strip() else "SCHEDULER_TOKEN isn't set: the scheduler is off")
    scheme, _, given = (request.headers.get("authorization") or "").partition(" ")
    same = hmac.compare_digest(given.strip().encode("utf-8"), token.encode("utf-8"))
    if scheme.lower() != "bearer" or not same:
        raise errors.scheduler_unauthorized("a scheduler request with a missing or wrong token")


@router.post("/next")
async def scheduler_next(request: Request):
    """Does one unit of a job: {"job", "slot"} -> scheduler_service.run_next's answer, always with 200."""
    # The body is read here, not declared as a model: FastAPI would check it first, and answer 422 to someone
    # without a token
    authorize(request)
    try:
        body = await request.json()
    except ValueError:
        body = None
    body = body if isinstance(body, dict) else {}
    try:
        return await scheduler_service.run_next(body.get("job"), body.get("slot"))
    except WatchStoreUnavailable as e:
        raise errors.follow_unavailable(f"scheduler: {e}") from e
    except ValueError as e:
        raise errors.scheduler_bad_request(f"scheduler: {e}") from e


@router.get("/status")
async def scheduler_status(request: Request):
    """The last run's counts and time, and what's used of today's free limits. Never a topic."""
    authorize(request)
    try:
        return await scheduler_service.status()
    except WatchStoreUnavailable as e:
        raise errors.follow_unavailable(f"scheduler: {e}") from e
