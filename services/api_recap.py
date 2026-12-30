from fastapi import APIRouter

from services import errors, recap_service
from services import schedule_store as st
from services.cache_service import WatchStoreUnavailable

# --- Feature 6, Section I: the weekly recap, /api/follow/{id}/recap ---
# Redis only: it reads a recap the scheduler wrote and never writes one, so opening the page can't use up the
# day's Gemini calls. No trace, like reading the story log. server.py includes this router.

router = APIRouter()


@router.get("/api/follow/{watch_id}/recap")
async def api_recap(watch_id: str):
    """The topic's latest recap: this week's, else last week's (the shape is in feature-6-plan.md §2.4b).
    {"recap": null} when there is none and the scheduler is off."""
    try:
        exists, recap = await recap_service.latest(watch_id)
    except WatchStoreUnavailable as e:
        raise errors.follow_unavailable(str(e)) from e
    if not exists:
        raise errors.watch_not_found("recap: watch unknown, expired or malformed")
    if recap is None:
        if not st.scheduler_token():
            return {"recap": None}          # no scheduler, no recap ever: the page says nothing about one
        raise errors.no_recap("no recap this week or last week")
    return recap
