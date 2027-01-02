import asyncio
import math
import re
import time
import weakref
from datetime import date, datetime, timedelta, timezone

from services import cache_service, catchup_service, digest_service, errors, follow_service, observability, recap_service, usage
from services import rag_service as rag
from services import schedule_store as st
from services.cache_service import WatchStoreUnavailable
from services.safety import clef, privacy
from services.safety.limits import _env_int

# --- Feature 6, Section C: the check engine ---
# Does one unit of the scheduler's work per call: one topic checked, one recap written or one digest sent.
# An outside timer (Section D) asks again until the answer is "finished", so no request runs for minutes, and
# a crash loses at most the unit it hit.
#
# What keeps it safe to run twice and to crash (feature-6-plan.md, rule 3):
#   - a topic is locked while it's worked on, and marked done for this slot afterwards. A run that dies in
#     between leaves no mark: the lock ends by itself after 3 minutes and the topic is checked again, which
#     finds nothing twice, because a result and its seen articles are saved together (schedule_store).
#   - nothing is marked when Redis fails or a daily limit is reached: neither is the topic's fault.
#   - before each unit the real counters are read. A counter that can't be read means stop, never "plenty left".

# Topics per run. The catch-up has its own, smaller number: each one costs two GNews searches
TOPICS_PER_RUN = _env_int("SCHEDULER_TOPICS_PER_RUN", 8)
CATCH_UP_TOPICS = 4
LIMITS = {"daily": TOPICS_PER_RUN, "catch_up": min(CATCH_UP_TOPICS, TOPICS_PER_RUN), "recap": TOPICS_PER_RUN}
ACTIVE_DAYS = _env_int("SCHEDULER_ACTIVE_DAYS", 14)

# What visitors keep of each free daily limit
CHAT_RESERVE = _env_int("SCHEDULER_CHAT_RESERVE", 12, low=0)            # Gemini calls, both models together
GNEWS_STOP = usage.GNEWS_DAILY_LIMIT * 8 // 10                          # 80 of 100 searches
# Recaps may go further than checks, so a Sunday's catch-ups can't use up the recaps' share (A §4)
NEURON_STOP = {"daily": _env_int("SCHEDULER_NEURON_STOP", 6000), "recap": _env_int("SCHEDULER_RECAP_NEURON_STOP", 8000)}
NEURON_STOP["catch_up"] = NEURON_STOP["daily"]

SEARCHING = ("daily", "catch_up")       # jobs that search and embed; a recap reads stored results only
PACE_SECONDS = 30                       # between two check starts: Gemini embeds 30,000 tokens a minute (A §8)
LOCK_WAIT_SECONDS = 10                  # how soon to ask again while another run has the topic
UNIT_SECONDS = 150                      # one unit at most, so it ends before its 3-minute lock does

# When the last check started. In this process only: one process serves the app, and after a restart the
# worst case is one check that starts early.
_pace: dict[str, datetime | None] = {"started": None}

_SLOT = re.compile(r"(\d{4}-\d{2}-\d{2})-(am|pm)", re.ASCII)


def _answer(status: str, remaining: int = 0, reason: str | None = None, wait: int = 0) -> dict:
    return {"status": status, "remaining": remaining, "reason": reason, "wait": wait}


def slot_date(slot) -> date | None:
    """The UTC date of '2027-01-04-am', or None for anything that isn't a slot."""
    match = _SLOT.fullmatch(slot) if isinstance(slot, str) else None
    try:
        return date.fromisoformat(match.group(1)) if match else None
    except ValueError:                  # 2027-02-30
        return None


def recap_week(slot: str) -> str:
    """The week a slot's recaps are about: on Sunday the one that ends today, on any other day the one before.
    From the slot, not the clock: a Sunday run that goes on past midnight still writes Sunday's week."""
    day = slot_date(slot)
    if day.weekday() != 6:
        day -= timedelta(days=7)
    return st.week_of(datetime(day.year, day.month, day.day, tzinfo=timezone.utc))


# --- What's left of the free limits (#26) ---

async def used_today(now: datetime | None = None) -> dict:
    """{"gemini_left", "gnews_used", "neurons_used"} from the counters every request writes. None: unreadable."""
    models = [m.removeprefix("models/") for m in dict.fromkeys((rag.CHAT_MODEL, rag.FALLBACK_CHAT_MODEL))]
    day = usage.utc_day(now)
    *chats, gnews, neurons = await asyncio.gather(
        *(cache_service.get_usage(model, usage.quota_day(now)) for model in models),
        cache_service.get_usage(usage.GNEWS, day), cache_service.get_usage("clef", day))
    # A model Google already refused today has nothing left, whatever our own count says
    left = (None if any(counts is None for counts in chats) else
            sum(max(0, usage.daily_limit(model) - usage.used_today(counts)) for model, counts in zip(models, chats)
                if usage.exhausted(model) is None))
    searches = None if gnews is None else gnews.get("requests", 0)
    spent = None if neurons is None else neurons.get("neurons_x100", 0) / 100
    if day == usage.utc_day():
        # This process's own counts can be ahead of Redis (its writes run in the background)
        searches = None if searches is None else max(searches, usage.gnews_sent_today())
        spent = None if spent is None else max(spent, clef.neurons_today())
    return {"gemini_left": left, "gnews_used": searches, "neurons_used": None if spent is None else round(spent)}


async def _stop_reason(job: str, now: datetime) -> str | None:
    """The free limit that's nearly used, or None when this job may start another topic."""
    used = await used_today(now)
    left, searches, neurons = used["gemini_left"], used["gnews_used"], used["neurons_used"]
    reason = None
    if left is None or left < CHAT_RESERVE:
        reason = "gemini"
    elif job in SEARCHING and (searches is None or searches > GNEWS_STOP):
        reason = "gnews"
    elif neurons is None or neurons >= NEURON_STOP[job]:
        reason = "neurons"
    if reason:
        print(f"[INFO] SCHEDULER {job}: stopped ({reason}). Gemini calls left {left}, GNews searches {searches}, "
              f"neurons {neurons} (None: couldn't be read).")
    return reason


def _pace_left(now: datetime) -> int:
    """Seconds until the next check may start."""
    started = _pace["started"]
    if started is None:
        return 0
    left = PACE_SECONDS - (now - started).total_seconds()
    return min(PACE_SECONDS, math.ceil(left)) if left > 0 else 0


# --- One topic ---

async def _wants(job: str, slot: str, now: datetime, given: dict):
    """Which topics a job has something to do for (schedule_store.next_due's `wants`), so that the others don't
    take one of its places."""
    if job == "catch_up":
        return lambda c: catchup_service.wants(c["head"], **given)
    if job == "recap":
        # Not the ones already written: on Monday that leaves only last week's that failed or had no place
        ids, week = [c["id"] for c in await st.candidates(slot, job, ACTIVE_DAYS, now)], recap_week(slot)
        saved = await st._mget([st.recap_key(i, week) for i in ids], "recap read")
        written = {i for i, raw in zip(ids, saved) if raw is not None}
        # Only with something found in THAT week: entries live 8 days, and one from the week before must not take a place
        this_week = lambda items, at=None, *_: items > 0 and (at is None or st.week_of(st.parse(at) or now) == week)
        return lambda c: c["id"] not in written and any(this_week(*entry[2:]) for entry in c["head"].get("entries") or [])
    return None


async def _unit(job: str, watch_id: str, slot: str, given: dict):
    """The work itself, inside its trace. The time limit is in here, so a trace says "timeout", not "cancelled"."""
    observability.add_tags("scheduled")
    if job == "daily":
        work = follow_service.check(watch_id, source="auto")
    elif job == "catch_up":
        work = catchup_service.run(watch_id, **given)
    else:
        work = recap_service.write(watch_id, recap_week(slot), **given)
    # A check that runs out of time isn't cancelled (follow_service shields it): it may still save its
    # result. The second try then joins it, or finds nothing new.
    return await asyncio.wait_for(work, UNIT_SECONDS)

# One trace per topic that had work done (#30). Answers like "waiting" and "finished" never get here, so they
# cost nothing of the monthly trace limit.
_UNITS = {job: observability.request_span(f"scheduler {job}")(_unit) for job in LIMITS}


def _redis_failed(e: BaseException | None) -> bool:
    """Redis failed somewhere inside the unit: services turn that into their own AppError, raised from it."""
    for _ in range(6):
        if e is None:
            return False
        if isinstance(e, WatchStoreUnavailable):
            return True
        e = e.__cause__
    return False


def _daily_limit(e: Exception) -> bool:
    """Google or GNews said the day's free requests are used up. Every other topic would fail the same way."""
    models = (rag.CHAT_MODEL, rag.FALLBACK_CHAT_MODEL)
    return (errors.is_daily_quota_error(e) or getattr(e, "message", None) == errors.news_daily_limit().message
            or all(usage.exhausted(m.removeprefix("models/")) is not None for m in models))


async def _do(job: str, slot: str, watch_id: str, remaining: int, now: datetime, given: dict) -> dict:
    """Does the unit, marks it and counts it. The caller holds the topic's lock."""
    started, ref = time.perf_counter(), observability.short_hash(watch_id)
    try:
        result = await _UNITS[job](job=job, watch_id=watch_id, slot=slot, given=given)
        news = result is not None if job == "recap" else not (result or {}).get("nothing_new", True)
        answer, counts = _answer("worked", remaining - 1), {f"{job}_worked": 1, f"{job}_with_news": int(news)}
    except NotImplementedError:
        raise
    except Exception as e:
        log = privacy.for_log(getattr(e, "log", None) or f"{type(e).__name__}: {e}")
        if _redis_failed(e):
            raise WatchStoreUnavailable(f"Redis failed during a {job} unit: {log}") from e
        if getattr(e, "message", None) == errors.watch_not_found().message:
            # Unfollowed or expired while it ran: there's nothing left to do for this topic
            print(f"[INFO] SCHEDULER {job}: {ref} was unfollowed or expired.")
            # Whatever is left of it goes too, or it would take a place in every run until its records expire
            await st.forget(watch_id, now)
            answer, counts = _answer("worked", remaining - 1), {f"{job}_gone": 1}
        elif _daily_limit(e):
            print(f"[WARN] SCHEDULER {job}: stopped, a daily limit is reached: {log}")
            await _record(slot, given, stopped_daily_limit=1, seconds=round(time.perf_counter() - started))
            return _answer("stopped", remaining, "daily_limit")
        else:
            # Also for a bug: one topic that always breaks must not hold up all the others
            print(f"[{'WARN' if isinstance(e, errors.AppError) else 'ERROR'}] SCHEDULER {job}: {ref} failed: {log}")
            failures = await st.mark_failed(slot, job, watch_id, now)
            answer = _answer("failed", remaining - (failures >= st.MAX_FAILURES))
            counts = {f"{job}_failed": 1}
    if answer["status"] == "worked":
        await st.mark_done(slot, job, watch_id)
    seconds = round(time.perf_counter() - started)
    print(f"[INFO] SCHEDULER {job}: {ref} {answer['status']} in {seconds} s, {answer['remaining']} left.")
    await _record(slot, given, **counts, seconds=seconds)
    return answer


async def _next_topic(job: str, slot: str, now: datetime, given: dict) -> dict:
    wants = await _wants(job, slot, now, given)
    rank = (lambda c: catchup_service.articles(c["head"], now)) if job == "catch_up" else None
    due = await st.next_due(slot, job, LIMITS[job], ACTIVE_DAYS, now, wants, rank)
    watch_id, remaining = due["id"], due["remaining"]
    if watch_id is None:
        return _answer("finished")
    reason = await _stop_reason(job, now)
    if reason:
        await _record(slot, given, **{f"stopped_{reason}": 1})
        return _answer("stopped", remaining, reason)
    if job in SEARCHING and (wait := _pace_left(now)):
        return _answer("waiting", remaining, wait=wait)

    token = await st.lock(watch_id)
    if token is None:
        return _answer("waiting", remaining, wait=LOCK_WAIT_SECONDS)
    try:
        # Another run may have finished this topic between the choice above and the lock
        if (await st.next_due(slot, job, LIMITS[job], ACTIVE_DAYS, now, wants, rank))["id"] != watch_id:
            return _answer("waiting", remaining, wait=1)
        if job in SEARCHING:
            # Looked at and set without an await in between, so two runs can't both start now
            if wait := _pace_left(now):
                return _answer("waiting", remaining, wait=wait)
            _pace["started"] = now
        return await _do(job, slot, watch_id, remaining, now, given)
    finally:
        try:
            await st.unlock(watch_id, token)
        except WatchStoreUnavailable as e:
            print(f"[WARN] SCHEDULER: a lock couldn't be removed, it ends by itself in {st.LOCK_SECONDS} s: {e}")


async def _digest(slot: str, given: dict) -> dict:
    """Section F keeps its own marks (one per message), so there's no topic to choose or lock here. It needs none
    of the limits above."""
    started = time.perf_counter()
    sent = await digest_service.send_next(slot, **given)
    answer = _answer(sent["status"], sent.get("remaining") or 0, sent.get("reason"), sent.get("wait") or 0)
    if answer["status"] in ("worked", "failed", "stopped"):
        await _record(slot, given, **{f"digest_{answer['status']}": 1}, seconds=round(time.perf_counter() - started))
    return answer


async def run_next(job: str, slot: str, now: datetime | None = None) -> dict:
    """
    One unit of `job` in this slot ('2027-01-04-am'): {"status", "remaining", "reason", "wait"}.
      worked    one topic (or digest) done; ask again
      failed    one failed; ask again, it comes back later in the run, once
      waiting   nothing may start for `wait` more seconds (the pace between two checks, or another run has the lock)
      finished  this job has nothing left in this slot
      stopped   the job must end: a free limit is nearly used (`reason`)
    Raises WatchStoreUnavailable when Redis fails, with nothing marked, and ValueError for an unknown job or slot.
    """
    if job not in st.JOBS or slot_date(slot) is None:
        raise ValueError("unknown job or slot")
    # Only a test moves the clock; the other sections' functions then get the same `now`
    given = {} if now is None else {"now": now}
    try:
        if job == "digest":
            return await _digest(slot, given)
        return await _next_topic(job, slot, now or st.utc_now(), given)
    except NotImplementedError as e:
        print(f"[INFO] SCHEDULER {job}: not built yet ({e}), so there's nothing to do.")
        return _answer("finished")


# --- The run's record (#29): counts only, never a topic ---

_record_locks: "weakref.WeakValueDictionary[str, asyncio.Lock]" = weakref.WeakValueDictionary()

async def _record(slot: str, given: dict, **counts: int):
    """Adds to the slot's counts. "last_at" is a time kept as a count (the app's Redis user may add to a hash, not
    set a field), so it's read and moved forward under a lock. A failure here is only logged: the unit is done
    and marked, and reporting an error would make the caller repeat it."""
    lock = _record_locks.get(slot)
    if lock is None:
        lock = _record_locks[slot] = asyncio.Lock()
    at = int((given.get("now") or st.utc_now()).timestamp())
    try:
        async with lock:
            last = (await st.read_run(slot)).get("last_at", 0)
            await st.add_to_run(slot, **{k: v for k, v in counts.items() if v}, last_at=max(0, at - last))
    except WatchStoreUnavailable as e:
        print(f"[WARN] SCHEDULER: the run's counts couldn't be saved: {e}")


async def status(now: datetime | None = None) -> dict:
    """{"slot": the current one, "last_run": {"slot", "at", "counts"} or None, "limits": used_today()}. The last run
    is the newest slot with a record, as far back as records are kept."""
    now = now or st.utc_now()
    last_run = None
    slots = dict.fromkeys(st.slot_of(now - timedelta(hours=6 * n)) for n in range(4 * st.RUN_TTL // 86400))
    for slot in slots:
        counts = await st.read_run(slot)
        if counts:
            at = counts.pop("last_at", 0)
            last_run = {"slot": slot, "at": st.iso(datetime.fromtimestamp(at, timezone.utc)) if at else None, "counts": counts}
            break
    return {"slot": st.slot_of(now), "last_run": last_run, "limits": await used_today(now)}
