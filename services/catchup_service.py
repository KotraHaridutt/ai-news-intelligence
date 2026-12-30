from datetime import datetime, timedelta

from services import errors, follow_service, schedule_store
from services.news_fetcher import GNEWS_DELAY_HOURS, GNEWS_MAX_ARTICLES, MAX_LOOKBACK_HOURS

# --- Feature 6, Section H: the catch-up search ---
# A check gets GNews's 10 best matches for its day. On a busy day there were more, and no later check looks at
# that day again. On Sunday evening the topic's busiest day of the week is searched once more in two halves:
# 10 of each, so up to 10 articles that day's check couldn't get (feature-6 A §3). The rest is an ordinary
# check: what the reader already knows is left out by meaning, and the result waits as unread.
#
# Which day was busiest is known without a search: every check stores how many articles GNews had for its
# window (the head's "totals", schedule_store.save_check).

PARTS = 2       # a day's two 12-hour halves


def _hour(moment: datetime) -> datetime:
    return moment.replace(minute=0, second=0, microsecond=0)


def _busiest(head: dict | None, now: datetime | None = None) -> tuple[dict | None, float]:
    """
    ({"from", "to", "parts"}, its articles) of the checked window with the most articles, or (None, 0) when none
    had more than the 10 a search returns: then every article of it was already found.

    A "day" is what one check searched: about 24 h with a check a day, longer for a topic that had to wait its
    turn. Only what GNews can still search counts: its last 7 days, up to its 12-hour delay. A day partly
    outside is cut, and its articles are counted for the part that is left (assumed evenly spread), so the
    first day of the week isn't lost over a few minutes.
    """
    now = now or schedule_store.utc_now()
    earliest = now - timedelta(hours=MAX_LOOKBACK_HOURS)
    if _hour(earliest) < earliest:
        earliest = _hour(earliest) + timedelta(hours=1)           # up, as in check_window
    latest = _hour(now - timedelta(hours=GNEWS_DELAY_HOURS))

    best, most = None, GNEWS_MAX_ARTICLES
    for day in (head or {}).get("totals") or []:
        if not isinstance(day, dict) or not isinstance(day.get("total"), (int, float)):
            continue
        begin, finish = schedule_store.parse(day.get("from")), schedule_store.parse(day.get("to"))
        if begin is None or finish is None:
            continue
        # The end goes DOWN to the hour: the next check began at that same hour (check_window), so the
        # minutes after it belong to the next day
        start, end = max(_hour(begin), earliest), min(_hour(finish), latest)
        if end <= start:
            continue
        expected = day["total"] * min(1.0, (end - start) / (finish - begin))
        if expected > GNEWS_MAX_ARTICLES and expected >= most:    # equally busy: the later one, newer news
            best, most = {"from": schedule_store.iso(start), "to": schedule_store.iso(end), "parts": PARTS}, expected
    return best, (most if best else 0.0)


def busiest_day(head: dict | None, now: datetime | None = None) -> dict | None:
    return _busiest(head, now)[0]


def articles(head: dict | None, now: datetime | None = None) -> float:
    """How many articles the busiest day had: with more topics than Sunday has room for, the fullest days go first
    (section J). In the queue's own order the same topics would come first every week."""
    return _busiest(head, now)[1]


def wants(head: dict, now: datetime | None = None) -> bool:
    """Whether a topic's head (schedule_store) shows a day busy enough to search again."""
    return busiest_day(head, now) is not None


async def run(watch_id: str, now: datetime | None = None) -> dict:
    """
    One check of the topic's busiest day, saved with source "catch_up": 2 GNews searches and at most 1 Gemini
    call. Returns the check's response; nothing missed is a normal result (nothing_new). Without a busy day
    nothing is searched, and the answer says only that there is nothing new.
    Raises WatchStoreUnavailable, or the check's own AppErrors: then nothing was saved and it can run again.
    """
    head = await schedule_store.head(watch_id)
    if head is None:
        raise errors.watch_not_found(f"watch {watch_id!r} expired or was unfollowed before its catch-up")
    window = busiest_day(head, now)
    if window is None:
        print("[INFO] CATCH-UP: no day with more articles than one search returns. Nothing searched.")
        return {"watch_id": watch_id, "new_stories": [], "updates": [], "nothing_new": True, "searched": False}
    print(f"[INFO] CATCH-UP: searching {window['from']} to {window['to']} again in {PARTS} parts.")
    return await follow_service.check(watch_id, source="catch_up", window=window)
