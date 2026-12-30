from fastapi import APIRouter
from pydantic import BaseModel

from services import errors, schedule_store
from services.cache_service import WatchStoreUnavailable

# --- Feature 6, Section E: unread results ---
# What the scheduler found while the reader was away. Redis only: no GNews or Gemini call, and no trace,
# like reading the story log. server.py includes this router.

router = APIRouter()

# The page asks for a longer list in several requests (static/updates.js)
MAX_TOPICS = 50


class UnreadRequest(BaseModel):
    watch_ids: list[str]

class ReadRequest(BaseModel):
    # The newest entry that was on the reader's screen: "h12"
    up_to: str


@router.post("/api/follow/unread")
async def api_unread(req: UnreadRequest):
    """
    The badge of every topic in this browser's list, in one request: {"topics": {id: {"entries", "items",
    "up_to", "last_auto_at"}}}. A topic that expired, was unfollowed or never existed is None: one old topic
    must not take the other badges away. Loading the page is a visit (schedule_store writes it at most once
    an hour), so these topics live 30 more days and keep being checked.
    """
    ids = list(dict.fromkeys(req.watch_ids))
    if len(ids) > MAX_TOPICS:
        raise errors.invalid_request(f"unread: {len(ids)} topics (at most {MAX_TOPICS})")
    try:
        # The visit first: it creates the badge's record for topics followed before feature 6
        alive = await schedule_store.visit(ids)
        counts = await schedule_store.unread(ids)
    except WatchStoreUnavailable as e:
        raise errors.unread_unavailable(str(e)) from e
    # A topic that exists without a readable summary has nothing to count. It must not look expired
    nothing = {"entries": 0, "items": 0, "up_to": None, "last_auto_at": None}
    return {"topics": {i: (counts[i] or nothing) if alive[i] else None for i in ids}}


@router.get("/api/follow/{watch_id}/history")
async def api_history(watch_id: str):
    """The topic's stored results, oldest first, each with "unread". Reading them doesn't mark them as read:
    the page does that once they are on the screen."""
    try:
        exists = (await schedule_store.visit([watch_id]))[watch_id]
        entries = await schedule_store.history(watch_id) if exists else []
    except WatchStoreUnavailable as e:
        raise errors.unread_unavailable(str(e)) from e
    if not exists:
        raise errors.watch_not_found("history: watch unknown, expired or malformed")
    return {"watch_id": watch_id, "entries": entries}


@router.post("/api/follow/{watch_id}/read")
async def api_read(watch_id: str, req: ReadRequest):
    """Everything up to this entry was on the reader's screen. The mark never moves backwards, so a late or
    repeated request changes nothing. Returns where it is now."""
    if schedule_store.entry_number(req.up_to) is None:
        raise errors.invalid_request("read: up_to isn't an entry id")
    try:
        mark = await schedule_store.mark_read(watch_id, req.up_to)
    except WatchStoreUnavailable as e:
        raise errors.unread_unavailable(str(e)) from e
    if mark is None:
        raise errors.watch_not_found("read: watch unknown, expired or malformed")
    return {"watch_id": watch_id, "read_up_to": f"h{mark}"}
