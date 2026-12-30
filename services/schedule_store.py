import json
import os
import secrets
import weakref
from asyncio import Lock, gather
from datetime import datetime, timedelta, timezone

from services import cache_service
from services.cache_service import KEY_VERSION, WATCH_TTL, WatchStoreUnavailable, is_valid_id, watch_key

# --- Feature 6, Section B: what the scheduler, the unread badge, the digest and the recap store ---
# A followed topic's snapshot (v1:watch:<id>, cache_service) says what the reader was already told. This
# module keeps what was FOUND until the reader has seen it, and which topics to check automatically.
#
#   v1:hist:<id>    the results with something new, newest last (8 days, 14 at most)
#   v1:head:<id>    a small summary of them (under 1 KB), so the badge never reads a snapshot or a history
#   v1:visit:<id>   when the reader last came, and up to which entry they have read
#   v1:watches      every followed topic, scored by its last automatic check (longest wait first)
#
# Rules every function keeps:
#   - A result is stored in the same MULTI/EXEC that marks its articles as seen (save_check): otherwise a
#     crash between the two would lose that news for good, because seen articles are never shown again.
#   - Only a visit extends a topic's 30 days. A check writes with KEEPTTL and XX: it keeps the expiry as it
#     is at that moment, and can't bring back a topic that expired or was unfollowed while it ran.
#   - What was read is its own key: inside the snapshot, a check that started before the reader opened the
#     page would write its older copy back.
#   - Like followed topics (and unlike the caches), a failed read or write raises WatchStoreUnavailable.
#     Nothing here fails silently.
# Redis commands used must be on the app user's list (feature-6 A §7): no TTL, no EVAL, no WATCH.

HISTORY_DAYS = 8
HISTORY_MAX = 14
TOTALS_MAX = 30                         # search totals kept for the catch-up search (Section H): the last 8 days, 3 KB at most
VISIT_EVERY = timedelta(hours=1)        # a page that is reloaded often writes its visit at most this often
VISITS_AT_ONCE = 10                     # each one is two round trips to Redis
LOCK_SECONDS = 180
DONE_TTL = 3 * 24 * 60 * 60
RUN_TTL = 14 * 24 * 60 * 60
RECAP_TTL = 30 * 24 * 60 * 60
MIN_TOKEN_LENGTH = 32                   # SCHEDULER_TOKEN
MAX_FAILURES = 2                        # a topic that failed gets one more try in the same run

SOURCES = ("manual", "auto", "catch_up")
JOBS = ("daily", "catch_up", "recap", "digest")

WATCHES = f"{KEY_VERSION}:watches"
DIGESTS = f"{KEY_VERSION}:digests"


# --- Keys ---

def hist_key(watch_id: str) -> str:
    return f"{KEY_VERSION}:hist:{watch_id}"

def head_key(watch_id: str) -> str:
    return f"{KEY_VERSION}:head:{watch_id}"

def visit_key(watch_id: str) -> str:
    return f"{KEY_VERSION}:visit:{watch_id}"

def lock_key(watch_id: str) -> str:
    return f"{KEY_VERSION}:sched:lock:{watch_id}"

def done_key(slot: str, job: str, item_id: str) -> str:
    return f"{KEY_VERSION}:sched:done:{slot}:{job}:{item_id}"

def run_key(slot: str) -> str:
    return f"{KEY_VERSION}:sched:run:{slot}"

def recap_key(watch_id: str, week: str) -> str:
    return f"{KEY_VERSION}:recap:{watch_id}:{week}"

def digest_key(sub_id: str) -> str:
    return f"{KEY_VERSION}:digest:{sub_id}"

def digest_addr_key(address_hash: str) -> str:
    return f"{KEY_VERSION}:digest:addr:{address_hash}"

def digest_sent_key(slot: str, sub_id: str) -> str:
    return f"{KEY_VERSION}:digest:sent:{slot}:{sub_id}"


# --- Time ---

def scheduler_token() -> str:
    """SCHEDULER_TOKEN, or "" when it isn't set or short enough to guess: then the scheduler is off, and the page
    must not promise what only the scheduler does (a weekly recap, a digest). Read on each call."""
    token = (os.getenv("SCHEDULER_TOKEN") or "").strip()
    return token if len(token) >= MIN_TOKEN_LENGTH else ""

def utc_now() -> datetime:
    return datetime.now(timezone.utc)

def iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="milliseconds")

def parse(value) -> datetime | None:
    try:
        moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)

def slot_of(moment: datetime) -> str:
    """The run a moment belongs to: '2027-01-04-am' (UTC date). Only Sunday has a second run, from 13:00
    UTC, so a late backup run on any other day is still that day's 'am' run and finds its work done."""
    moment = moment.astimezone(timezone.utc)
    return f"{moment:%Y-%m-%d}-{'pm' if moment.weekday() == 6 and moment.hour >= 13 else 'am'}"

def week_of(moment: datetime) -> str:
    """The ISO week, Monday to Sunday: '2027-W01'."""
    year, week, _ = moment.astimezone(timezone.utc).isocalendar()
    return f"{year}-W{week:02d}"


# --- Reading and writing JSON values ---

def _load(raw, default, what: str):
    if raw is None:
        return default
    try:
        value = json.loads(raw)
    except ValueError as e:
        print(f"[WARN] Corrupt {what}: {e}")
        return default
    return value if isinstance(value, type(default)) else default

async def _call(action: str, fn):
    return await cache_service._watch_call(action, fn)

async def _mget(keys: list[str], action: str) -> list:
    """Strict: a failed read raises, it's never 'nothing there'."""
    if not keys:
        return []
    return await _call(action, lambda c: c.mget(keys))

async def _transaction(action: str, build):
    """build(pipe) adds the commands; all of them run in one MULTI/EXEC. Returns their results."""
    async def run(client):
        pipe = client.pipeline(transaction=True)
        build(pipe)
        return await pipe.execute()
    return await _call(action, run)

def _valid(watch_ids) -> list[str]:
    return [i for i in dict.fromkeys(watch_ids) if is_valid_id(i)]


# A visit and a read mark both rewrite v1:visit:<id>. The page sends them close together, and without a
# lock the visit could write back an older read mark. One process serves the app, so a lock here is enough.
_visit_locks: "weakref.WeakValueDictionary[str, Lock]" = weakref.WeakValueDictionary()

def _visit_lock(watch_id: str) -> Lock:
    lock = _visit_locks.get(watch_id)
    if lock is None:
        lock = _visit_locks[watch_id] = Lock()
    return lock


# --- Entries ---

def entry_number(entry_id) -> int | None:
    """'h12' or 12 -> 12; anything else -> None."""
    if isinstance(entry_id, bool):
        return None
    if isinstance(entry_id, int):
        return entry_id if entry_id >= 0 else None
    text = str(entry_id or "")
    digits = text[1:]
    return int(digits) if text[:1] == "h" and digits.isascii() and digits.isdigit() and len(digits) <= 9 else None

def items_in(result: dict) -> int:
    """What the badge counts: new stories plus known stories with new facts."""
    return len(result.get("new_stories") or []) + len(result.get("updates") or [])

def has_note(result: dict) -> bool:
    """Something the reader should know although nothing new could be shown: articles found but not readable, or days
    that couldn't be searched. The next check starts after them, so it's told now or never."""
    return bool(result.get("unreadable") or (result.get("window") or {}).get("gap_not_covered"))

def _empty_head() -> dict:
    # entries: [[number, source, items, at], ...], the same entries as in v1:hist, without their text. Topics
    # saved before section J have no "at" until their next check
    return {"last": 0, "entries": [], "last_auto_at": None, "totals": []}

def _unread_numbers(head: dict, read_up_to: int) -> list[tuple[int, int]]:
    """[(number, items)] not read yet. A manual check's result is never unread: its reader was looking at it."""
    return [(number, items) for number, source, items, *_ in head.get("entries") or []
            if source != "manual" and number > read_up_to]


# --- Visits ---

async def visit(watch_ids, now: datetime | None = None, force: bool = False) -> dict[str, bool]:
    """
    The reader came: their topics live 30 more days and are checked automatically for the next 14. Puts
    each topic on the list (v1:watches) and creates its history the first time, so topics followed before
    feature 6 join here. Returns {id: whether the topic exists}. A topic visited within the last hour isn't
    written again, unless force.
    """
    now = now or utc_now()
    ids = _valid(watch_ids)
    alive = {i: False for i in watch_ids if isinstance(i, str)}
    records = await _mget([visit_key(i) for i in ids], "visit read")
    due = []
    for watch_id, raw in zip(ids, records):
        last = parse(_load(raw, {}, "visit record").get("last_visit_at"))
        if not force and last is not None and now - last < VISIT_EVERY:
            alive[watch_id] = True
        else:
            due.append(watch_id)
    if not due:
        return alive

    # EXPIRE answers 0 for a key that doesn't exist: an expired or unfollowed topic isn't registered again
    async def extend(client):
        pipe = client.pipeline(transaction=False)
        for watch_id in due:
            pipe.expire(watch_key(watch_id), WATCH_TTL)
        return await pipe.execute()
    exists = await _call("visit", extend)
    for watch_id, found in zip(due, exists):
        alive[watch_id] = bool(found)
    there = [i for i in due if alive[i]]
    for start in range(0, len(there), VISITS_AT_ONCE):
        await gather(*(_write_visit(i, now) for i in there[start:start + VISITS_AT_ONCE]))
    return alive

async def _write_visit(watch_id: str, now: datetime, read_up_to: int = 0) -> int:
    """Writes the visit; the read mark only ever moves forward. Returns it."""
    async with _visit_lock(watch_id):
        [raw] = await _mget([visit_key(watch_id)], "visit read")
        mark = max(int(_load(raw, {}, "visit record").get("read_up_to") or 0), read_up_to)
        record = json.dumps({"last_visit_at": iso(now), "read_up_to": mark})

        def build(pipe):
            pipe.set(visit_key(watch_id), record, ex=WATCH_TTL)
            for key, empty in ((hist_key(watch_id), []), (head_key(watch_id), _empty_head())):
                pipe.set(key, json.dumps(empty), ex=WATCH_TTL, nx=True)
                pipe.expire(key, WATCH_TTL)
            pipe.zadd(WATCHES, {watch_id: now.timestamp()}, nx=True)       # nx: keeps its place in the queue
        await _transaction("visit write", build)
        return mark

async def mark_read(watch_id: str, up_to, now: datetime | None = None) -> int | None:
    """Everything up to this entry ('h12' or 12) has been on the reader's screen. Never moves backwards, and
    never past the newest stored entry. Returns the mark, or None when the topic doesn't exist."""
    number = entry_number(up_to)
    if number is None:
        raise ValueError(f"not an entry id: {up_to!r}")
    now = now or utc_now()
    if not (await visit([watch_id], now)).get(watch_id):
        return None
    [raw] = await _mget([head_key(watch_id)], "head read")
    return await _write_visit(watch_id, now, min(number, int(_load(raw, _empty_head(), "head").get("last") or 0)))


# --- Unread ---

async def unread(watch_ids) -> dict[str, dict | None]:
    """For the badge, in one round trip: {id: {"entries", "items", "up_to", "last_auto_at"}}, None for a topic
    without a head (unknown, expired, or followed before feature 6 and not visited since)."""
    ids = _valid(watch_ids)
    values = await _mget([head_key(i) for i in ids] + [visit_key(i) for i in ids], "unread read")
    out = {i: None for i in watch_ids if isinstance(i, str)}
    for watch_id, raw_head, raw_visit in zip(ids, values, values[len(ids):]):
        if raw_head is None:
            continue
        head = _load(raw_head, _empty_head(), "head")
        waiting = _unread_numbers(head, int(_load(raw_visit, {}, "visit record").get("read_up_to") or 0))
        out[watch_id] = {"entries": len(waiting), "items": sum(items for _, items in waiting),
                         "up_to": f"h{waiting[-1][0]}" if waiting else None, "last_auto_at": head.get("last_auto_at")}
    return out

async def history(watch_id: str) -> list[dict]:
    """The stored entries, oldest first, each with "unread"."""
    if not is_valid_id(watch_id):
        return []
    raw_hist, raw_visit = await _mget([hist_key(watch_id), visit_key(watch_id)], "history read")
    mark = int(_load(raw_visit, {}, "visit record").get("read_up_to") or 0)
    return [{**e, "unread": e.get("source") != "manual" and (entry_number(e.get("id")) or 0) > mark}
            for e in _load(raw_hist, [], "history")]

async def head(watch_id: str) -> dict | None:
    """The topic's summary (v1:head), or None when the topic doesn't exist: it lives exactly as long as the topic."""
    if not is_valid_id(watch_id):
        return None
    [raw] = await _mget([head_key(watch_id)], "head read")
    return None if raw is None else {**_empty_head(), **_load(raw, _empty_head(), "head")}

async def week_entries(watch_id: str, week: str) -> list[dict]:
    """The entries found in an ISO week ('2027-W01'), oldest first: what a recap is written from."""
    return [e for e in await history(watch_id) if (at := parse(e.get("at"))) is not None and week_of(at) == week]


# --- Saving a check ---

async def save_check(watch_id: str, snapshot: dict, result: dict | None, source: str, now: datetime | None = None,
                     total: dict | None = None) -> str | None:
    """
    The check's three writes in one MULTI/EXEC: the snapshot (its articles are now seen), the result when it
    has something new (an automatic one also when it has a note), and the badge's summary. All or nothing. Returns the entry's id ('h12'), "" when there
    was nothing new to keep, or None when the topic no longer exists (expired, or unfollowed during the
    check): then nothing was saved.
    total: {"from", "to", "total"}, how many articles GNews had for this window (for the catch-up search).
    """
    if source not in SOURCES:
        raise ValueError(f"unknown source: {source!r}")
    now = now or utc_now()
    keys = [hist_key(watch_id), head_key(watch_id), visit_key(watch_id)]
    raw_hist, raw_head, raw_visit = await _mget(keys, "history read")
    if raw_hist is None or raw_head is None:
        # A topic that never had a visit since feature 6 was deployed. Without the keys, the XX writes below
        # would mark the articles as seen and drop the result.
        def create(pipe):
            pipe.set(keys[0], "[]", ex=WATCH_TTL, nx=True)
            pipe.set(keys[1], json.dumps(_empty_head()), ex=WATCH_TTL, nx=True)
        await _transaction("history create", create)

    stored = _load(raw_hist, [], "history")
    head = {**_empty_head(), **_load(raw_head, _empty_head(), "head")}
    mark = int(_load(raw_visit, {}, "visit record").get("read_up_to") or 0)
    entries, entry_id = _keep_recent(stored, now, mark), ""
    if result is not None and (items_in(result) or (source != "manual" and has_note(result))):
        # Above every number ever used, even if one of the records was lost: a reused number could look read
        number = 1 + max([int(head.get("last") or 0), mark, *(entry_number(e["id"]) for e in entries)])
        entry_id = f"h{number}"
        entries = _keep_recent(entries + [{"id": entry_id, "at": iso(now), "source": source, "result": result}], now, mark)
        head["last"] = number
    head["entries"] = [[entry_number(e["id"]), e["source"], items_in(e["result"]), e["at"]] for e in entries]
    if source == "auto":
        head["last_auto_at"] = iso(now)
    if total and total.get("total") is not None:
        # By age, not by number: a reader who checks often must not push the week's earlier days out
        oldest = now - timedelta(days=HISTORY_DAYS)
        head["totals"] = [t for t in (head.get("totals") or []) + [total]
                          if isinstance(t, dict) and (parse(t.get("to")) or oldest) >= oldest][-TOTALS_MAX:]

    def build(pipe):
        pipe.set(watch_key(watch_id), json.dumps(snapshot), xx=True, keepttl=True)
        pipe.set(keys[1], json.dumps(head), xx=True, keepttl=True)
        if entries != stored:
            pipe.set(keys[0], json.dumps(entries), xx=True, keepttl=True)
        if source == "auto":
            pipe.zadd(WATCHES, {watch_id: now.timestamp()}, xx=True)        # to the back of the queue
    saved = await _transaction("check write", build)
    if not saved[0]:
        # The topic is gone, but its history may just have been created above, or written before unfollow
        # got to it: nothing of an unfollowed topic stays behind
        await forget(watch_id, now)
        return None
    return entry_id

def _keep_recent(entries: list[dict], now: datetime, read_up_to: int = 0) -> list[dict]:
    """8 days, 14 at most. Over 14, what the reader has seen goes first: their own checks must never push out
    news they haven't read."""
    oldest = now - timedelta(days=HISTORY_DAYS)
    kept = [e for e in entries if isinstance(e, dict) and entry_number(e.get("id")) is not None
            and isinstance(e.get("result"), dict) and (parse(e.get("at")) or oldest) >= oldest]
    over = len(kept) - HISTORY_MAX
    if over > 0:
        seen = [e["id"] for e in kept[:-1] if e.get("source") == "manual" or entry_number(e["id"]) <= read_up_to]
        drop = set((seen + [e["id"] for e in kept if e["id"] not in seen])[:over])
        kept = [e for e in kept if e["id"] not in drop]
    return kept

async def forget(watch_id: str, now: datetime | None = None):
    """Stop following: everything this module holds about the topic, its recaps included."""
    if not is_valid_id(watch_id):
        return
    now = now or utc_now()
    recaps = [recap_key(watch_id, week_of(now - timedelta(weeks=n))) for n in range(6)]       # RECAP_TTL and a bit

    def build(pipe):
        pipe.delete(hist_key(watch_id), head_key(watch_id), visit_key(watch_id), *recaps)
        pipe.zrem(WATCHES, watch_id)
    await _transaction("delete", build)


# --- The queue ---

async def candidates(slot: str, job: str, active_days: int, now: datetime | None = None) -> list[dict]:
    """
    Every topic on the list whose reader came in the last `active_days`, longest wait first:
    [{"id", "head", "done": bool, "failures": int}]. Topics that no longer exist are taken off the list.
    """
    now = now or utc_now()
    ids = [i.decode() if isinstance(i, bytes) else i for i in await _call("list read", lambda c: c.zrange(WATCHES, 0, -1))]
    found, gone = [], []
    for start in range(0, len(ids), cache_service.BATCH_SIZE):
        batch = ids[start:start + cache_service.BATCH_SIZE]
        values = await _mget([key for i in batch for key in (visit_key(i), head_key(i), done_key(slot, job, i))], "list read")
        for n, watch_id in enumerate(batch):
            raw_visit, raw_head, raw_done = values[3 * n:3 * n + 3]
            if raw_visit is None and raw_head is None:
                gone.append(watch_id)              # both live exactly as long as the topic
                continue
            last = parse(_load(raw_visit, {}, "visit record").get("last_visit_at"))
            if last is None or now - last > timedelta(days=active_days):
                continue
            mark = raw_done.decode() if isinstance(raw_done, bytes) else raw_done
            found.append({"id": watch_id, "head": _load(raw_head, _empty_head(), "head"), "done": mark == "done",
                          "failures": int(mark) if mark and mark.isdigit() else 0})
    if gone:
        await _call("list clean", lambda c: c.zrem(WATCHES, *gone))
    return found

async def next_due(slot: str, job: str, limit: int, active_days: int, now: datetime | None = None, wants=None,
                   rank=None) -> dict:
    """
    {"id": the topic to do next or None, "remaining": how many are left, this one included}. At most `limit`
    topics are started per slot and job; one that failed once comes back after the untried ones.
    wants(candidate) -> bool leaves out topics a job has nothing to do for (e.g. a recap without entries).
    rank(candidate) -> number puts the highest first instead of the longest wait (equal ones keep that order).
    """
    listed = [c for c in await candidates(slot, job, active_days, now) if wants is None or wants(c) or c["done"] or c["failures"]]
    started = sum(1 for c in listed if c["done"] or c["failures"])
    fresh = [c for c in listed if not c["done"] and not c["failures"]]
    if rank is not None:
        fresh.sort(key=rank, reverse=True)
    fresh = fresh[:max(0, limit - started)]
    again = [c for c in listed if not c["done"] and 0 < c["failures"] < MAX_FAILURES]
    todo = fresh + again
    return {"id": todo[0]["id"] if todo else None, "remaining": len(todo)}


# --- One run at a time, each step once ---

async def lock(watch_id: str) -> str | None:
    """A token when this caller got the topic, None when another run has it. Expires by itself after 3
    minutes, so a crashed run can't block a topic."""
    token = secrets.token_urlsafe(12)
    got = await _call("lock", lambda c: c.set(lock_key(watch_id), token, nx=True, ex=LOCK_SECONDS))
    return token if got else None

async def unlock(watch_id: str, token: str):
    """Only the run that set the lock removes it. GET then DEL, not one step (EVAL isn't allowed): the gap
    matters only if the lock expires inside it, and the topic is marked done by then."""
    raw = await _call("unlock", lambda c: c.get(lock_key(watch_id)))
    if raw is not None and (raw.decode() if isinstance(raw, bytes) else raw) == token:
        await _call("unlock", lambda c: c.delete(lock_key(watch_id)))

async def mark_done(slot: str, job: str, item_id: str):
    await _call("done mark", lambda c: c.set(done_key(slot, job, item_id), "done", ex=DONE_TTL))

async def mark_failed(slot: str, job: str, item_id: str, now: datetime | None = None) -> int:
    """Counts a failure and returns how many this item has had in this slot. After the last try the topic
    goes to the back of the queue: one that always fails must not take a place every single day."""
    now = now or utc_now()

    def build(pipe):
        pipe.incr(done_key(slot, job, item_id))
        pipe.expire(done_key(slot, job, item_id), DONE_TTL)
    failures = int((await _transaction("failure mark", build))[0])
    if failures >= MAX_FAILURES and job == "daily":
        await _call("failure mark", lambda c: c.zadd(WATCHES, {item_id: now.timestamp()}, xx=True))
    return failures


# --- The run's record: counts only, never a topic ---

async def add_to_run(slot: str, **counts: int):
    def build(pipe):
        for name, amount in counts.items():
            pipe.hincrby(run_key(slot), name, int(amount))
        pipe.expire(run_key(slot), RUN_TTL)
    await _transaction("run record", build)

async def read_run(slot: str) -> dict[str, int]:
    raw = await _call("run record", lambda c: c.hgetall(run_key(slot)))
    return {(k.decode() if isinstance(k, bytes) else k): int(v) for k, v in raw.items()}
