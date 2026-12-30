import asyncio
import base64
import hashlib
import hmac
import html
import json
import os
import re
import secrets
import weakref
from datetime import datetime, timedelta, timezone
from urllib.parse import quote, urlsplit

import nh3

from services import cache_service, channels, errors, observability, recap_service
from services import schedule_store as st
from services.cache_service import WATCH_TTL, WatchStoreUnavailable, is_valid_id, limit_key
from services.channels import ChannelError
from services.safety import text as T

# --- Feature 6, Section F: the daily digest, server side ---
# A reader leaves an address, confirms it from a link in an email, and gets the new results of the topics they
# chose. No GNews or Gemini call: everything in a digest was stored by a check (schedule_store).
#
#   v1:digest:<id>          one subscription: address, topics, what was already sent. 24 h until it's confirmed,
#                           then 30 days after the last visit to one of its topics
#   v1:digest:addr:<hash>   the subscription of an address: {"on": id, "pending": id}
#   v1:digest:salt          random, made once: without it a key's name can't be matched to an address
#   v1:digests              every confirmed subscription, scored by its last message (longest wait first)
#
# Rules every function keeps:
#   - An address never appears in a log, a trace, an error or a key's name. Logs use a hash of the id.
#   - Nothing is sent before the address's owner clicked in the confirmation, except that one message. It has
#     no text a stranger can choose, not even a topic, or it could carry someone's advertising.
#   - Never twice: the "sent" mark is set before sending, and removed only when the message surely wasn't sent.
#     Never lost: what a digest held is noted only after it was sent, so otherwise it goes into the next one.
#   - A digest marks nothing as read. The badge on the page is the reader's, not the mail service's.
# Every storage failure raises WatchStoreUnavailable, like the rest of feature 6.

PENDING_TTL = 24 * 60 * 60
ADDRESS_WAIT = 24 * 60 * 60             # one confirmation per address in this time
MAX_TOPICS = 50                         # like the badge's request (api_updates)
STORIES_PER_TOPIC = 5
LINKS_PER_STORY = 3

# Resend's free plan: 100 messages a day and 3,000 a month. 90 a day stays inside both, also in a month of 31
# days. Confirmations have their own, smaller share, so a flood of sign-ups can't use up the readers' digests.
MAILS_PER_DAY = 90
CONFIRMATIONS_PER_DAY = 30
_COUNTER_TTL = 2 * 24 * 60 * 60

SALT = f"{cache_service.KEY_VERSION}:digest:salt"

STOPPED_MESSAGE = "You're unsubscribed. We don't have this address any more."

_TOKEN = re.compile(r"[A-Za-z0-9_-]{32,128}", re.ASCII)
# The form only; whether the address exists is what the confirmation finds out. ASCII, one "@", a domain with a dot
_LOCAL = r"[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+(?:\.[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+)*"
_LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
_ADDRESS = re.compile(rf"(?P<local>{_LOCAL})@(?P<domain>(?:{_LABEL}\.)+(?!\d+$){_LABEL})", re.ASCII)


# --- On or off ---

def base_url() -> str | None:
    """The app's address for the links in an email. Never the request's Host header: a stranger chooses that one,
    and the link would then take the reader, with their token, to the stranger's site."""
    base = ((os.getenv("DIGEST_BASE_URL") or "").strip() or (os.getenv("RENDER_EXTERNAL_URL") or "").strip()).rstrip("/")
    try:
        parts = urlsplit(base)
        good = parts.hostname and not parts.query and not parts.fragment and (
            parts.scheme == "https" or (parts.scheme == "http" and parts.hostname in ("127.0.0.1", "localhost")))
    except ValueError:
        good = False
    return base if good and not re.search(r"[\s\"'<>]", base) else None


def enabled() -> bool:
    """Also needs the scheduler: without it nobody would ever send the digest a reader signed up for."""
    return channels.configured() and base_url() is not None and bool(st.scheduler_token())


# --- Addresses and tokens ---

def _parse_address(value) -> tuple[str, str]:
    """(local part, domain in lower case). Raises the reader's error, without the address in it."""
    text = value.strip() if isinstance(value, str) else ""
    match = _ADDRESS.fullmatch(text) if len(text) <= 254 else None
    if match is None or len(match["local"]) > 64:
        raise errors.digest_bad_address("digest: the address has the wrong form")
    return match["local"], match["domain"].lower()

def _hashed(token: str) -> str:
    return hashlib.sha256(token.encode("ascii")).hexdigest()[:32]

def _keyed(salt: str, text: str) -> str:
    """43 letters, digits, "-" and "_"."""
    return base64.urlsafe_b64encode(hmac.digest(salt.encode(), text.encode(), "sha256")).decode().rstrip("=")

def _stop_token(salt: str, local: str, domain: str) -> str:
    """Belongs to the address, not to one subscription: the link in an old email must still stop the digest of
    someone who signed up again since. The address's key is this token's hash, so the token finds it."""
    return _keyed(salt, f"stop:{local}@{domain}".lower())

def _limit_hash(salt: str, local: str, domain: str) -> str:
    """For "one confirmation per address": me+1@ and me+2@ are one inbox."""
    return _hashed(_keyed(salt, f"limit:{local.split('+', 1)[0] or local}@{domain}".lower()))

async def _salt() -> str:
    def build(pipe):
        pipe.set(SALT, secrets.token_urlsafe(32), nx=True)
        pipe.get(SALT)
    raw = (await st._transaction("digest salt", build))[1]
    return raw.decode() if isinstance(raw, bytes) else raw


# --- Records ---

# Sign-up, confirming, stopping and sending all read a record and write it back. One process serves the app, so
# a lock per address in memory is enough. Never held while a message is being sent.
_locks: "weakref.WeakValueDictionary[str, asyncio.Lock]" = weakref.WeakValueDictionary()

def _lock(address_hash: str) -> asyncio.Lock:
    lock = _locks.get(address_hash)
    if lock is None:
        lock = _locks[address_hash] = asyncio.Lock()
    return lock

async def _read(*keys: str) -> list[dict]:
    """{} for one that's missing or damaged."""
    return [st._load(raw, {}, "digest record") for raw in await st._mget(list(keys), "digest read")]

def _seconds_left(record: dict, now: datetime) -> int:
    expires = st.parse(record.get("expires_at"))
    return max(60, round((expires - now).total_seconds())) if expires else WATCH_TTL

async def _update(sub_id: str, address_hash: str, now: datetime, change):
    """change(record) edits the newest copy. XX: a subscription stopped meanwhile stays gone, address and all."""
    async with _lock(address_hash):
        [record] = await _read(st.digest_key(sub_id))
        if not record:
            return
        change(record)
        seconds = _seconds_left(record, now)

        def build(pipe):
            pipe.set(st.digest_key(sub_id), json.dumps(record), xx=True, ex=seconds)
            pipe.expire(st.digest_addr_key(address_hash), seconds)
        await st._transaction("digest write", build)

async def _remove(address_hash: str, only: str | None = None):
    """Deletes what's stored about an address: everything, or only one subscription of it."""
    async with _lock(address_hash):
        [known] = await _read(st.digest_addr_key(address_hash))
        ids = [i for i in (known.get("on"), known.get("pending")) if is_valid_id(i)]
        gone = ids if only is None else [only]
        left = {k: v for k, v in known.items() if v not in gone}
        # Someone who stops may sign up again at once: the link in their inbox is dead now, so "we've already sent
        # one today" would send them to it. A stranger can't use this: it takes a token from the owner's inbox
        waits = [] if only is not None else [r["wait"] for r in await _read(*(st.digest_key(i) for i in ids)) if r.get("wait")]

        def build(pipe):
            if gone:
                pipe.delete(*(st.digest_key(i) for i in gone), *waits)
                pipe.zrem(st.DIGESTS, *gone)
            if any(left.values()) and only is not None:
                pipe.set(st.digest_addr_key(address_hash), json.dumps(left), xx=True, keepttl=True)
            else:
                pipe.delete(st.digest_addr_key(address_hash))
        await st._transaction("digest delete", build)


# --- How many messages today ---

def _mail_counters(now: datetime) -> tuple[str, str]:
    day = f"{now.astimezone(timezone.utc):%Y-%m-%d}"
    return limit_key("digest_mail", day, "all"), limit_key("digest_confirm", day, "all")

async def _mails_today(now: datetime) -> tuple[int, int]:
    """(all messages, confirmations). Unlike a visitor's limits, a failed read raises: sending without knowing
    how much is left could use up the free plan."""
    return tuple(int(raw or 0) for raw in await st._mget(list(_mail_counters(now)), "digest count"))

async def _count_mail(now: datetime, confirmation: bool = False):
    """Before sending, so a crash can only count too much."""
    total, confirmations = _mail_counters(now)

    def build(pipe):
        for key in (total, confirmations) if confirmation else (total,):
            pipe.incr(key)
            pipe.expire(key, _COUNTER_TTL)
    await st._transaction("digest count", build)


# --- Signing up (#47, #48) ---

async def _followed(watch_ids) -> dict[str, dict]:
    """The chosen topics that exist: {id: {"query", "sent"}}. One at a time, a snapshot can be 0.5 MB."""
    ids = list(dict.fromkeys(i for i in watch_ids if is_valid_id(i))) if isinstance(watch_ids, list) else []
    if len(ids) > MAX_TOPICS:
        raise errors.digest_too_many_topics(MAX_TOPICS, f"digest: {len(ids)} topics")
    topics = {}
    for watch_id in ids:
        snapshot = await cache_service.get_watch(watch_id)
        if snapshot and snapshot.get("query"):
            topics[watch_id] = {"query": str(snapshot["query"]), "sent": 0}
    if not topics:
        raise errors.digest_no_topics(f"digest: {len(ids)} topics chosen, none exists")
    return topics


async def subscribe(address, watch_ids, now: datetime | None = None) -> dict:
    """
    Stores the sign-up for 24 hours and sends the confirmation. Nothing changes for an address that already has a
    digest until its owner confirms, and the answer is the same, so it doesn't tell a stranger who has one.
    """
    now = now or st.utc_now()
    if not enabled():
        raise errors.digest_unavailable("digest: the channel or the app's address isn't set")
    local, domain = _parse_address(address)
    topics = await _followed(watch_ids)
    sent, confirmations = await _mails_today(now)
    if sent >= MAILS_PER_DAY or confirmations >= CONFIRMATIONS_PER_DAY:
        raise errors.digest_unavailable(f"digest: {sent} messages today, {confirmations} of them confirmations")

    salt = await _salt()
    stop = _stop_token(salt, local, domain)
    address_hash, sub_id, secret = _hashed(stop), cache_service.new_id(), cache_service.new_id()
    addr_key = st.digest_addr_key(address_hash)
    wait_key = limit_key("digest_addr", "24h", _limit_hash(salt, local, domain))
    record = {"address": f"{local}@{domain}", "hash": address_hash, "confirm": secret, "stop": stop, "wait": wait_key,
              "confirmed_at": None, "created_at": st.iso(now), "expires_at": st.iso(now + timedelta(seconds=PENDING_TTL)), "topics": topics}
    async with _lock(address_hash):
        raw_wait, raw_known = await st._mget([wait_key, addr_key], "digest read")
        if raw_wait is not None:
            raise errors.digest_already_sent(max(1, int(raw_wait) - int(now.timestamp())), "digest: one confirmation per address a day")
        known = st._load(raw_known, {}, "digest record")
        has_digest = bool(known.get("on"))

        def build(pipe):
            pipe.set(wait_key, int(now.timestamp()) + ADDRESS_WAIT, ex=ADDRESS_WAIT)
            if is_valid_id(known.get("pending")):
                pipe.delete(st.digest_key(known["pending"]))
            pipe.set(st.digest_key(sub_id), json.dumps(record), ex=PENDING_TTL)
            value = json.dumps({"on": known.get("on"), "pending": sub_id})
            if has_digest:
                pipe.set(addr_key, value, xx=True, keepttl=True)
            else:
                pipe.set(addr_key, value, ex=PENDING_TTL)
        # One write for all: a failure can't leave "already sent" behind without a sign-up
        await st._transaction("digest sign-up", build)

    ref = observability.short_hash(sub_id)
    try:
        await _count_mail(now, confirmation=True)
        await channels.send(record["address"], _confirmation(sub_id + secret, len(topics), has_digest))
    except Exception as e:
        kind = e.kind if isinstance(e, ChannelError) else "later" if isinstance(e, WatchStoreUnavailable) else "unknown"
        print(f"[WARN] DIGEST {ref}: the confirmation wasn't sent: {e if isinstance(e, ChannelError) else type(e).__name__}")

        def undo(pipe):
            pipe.delete(wait_key)                               # the reader is asked to try again, so they must be able to
            if kind != "unknown":
                pipe.delete(st.digest_key(sub_id))              # unclear: the email may arrive, and its link has to work
        try:
            await st._transaction("digest sign-up undo", undo)
        except WatchStoreUnavailable as failed:
            print(f"[WARN] DIGEST {ref}: the sign-up couldn't be undone, it ends by itself in 24 hours: {failed}")
        if isinstance(e, WatchStoreUnavailable):
            raise
        log = f"digest: confirmation, {kind}"
        if kind == "address":
            raise errors.digest_bad_address(log) from None
        raise (errors.digest_unavailable if kind in ("setup", "limit") else errors.digest_not_sent)(log) from None
    print(f"[INFO] DIGEST {ref}: confirmation sent, {len(topics)} topics.")
    return {"status": "confirm_sent"}


# --- Confirming and stopping (#49) ---

def _names(record: dict) -> list[str]:
    return [topic["query"] for topic in record["topics"].values()]


async def confirm(token, now: datetime | None = None) -> dict:
    """The click in the confirmation: {"status": "on", "already", "topics"}. For an address that already has a
    digest, the new choice of topics replaces the old one, and what was sent before isn't sent again."""
    now = now or st.utc_now()
    expired = errors.digest_link_expired("digest: confirmation link unknown or expired")
    if not isinstance(token, str) or _TOKEN.fullmatch(token) is None:
        raise expired
    sub_id, secret = token[:22], token[22:]
    [record] = await _read(st.digest_key(sub_id))
    if not hmac.compare_digest(str(record.get("confirm") or ""), secret):
        raise expired
    if not record.get("confirmed_at"):
        async with _lock(record["hash"]):
            # Again inside the lock: a double click sends two requests
            [record, known] = await _read(st.digest_key(sub_id), st.digest_addr_key(record["hash"]))
            if not record:
                raise expired
            if not record.get("confirmed_at"):
                return await _start(sub_id, record, known, now)
    [current] = await _read(st.digest_key(record["became"])) if record.get("became") else [record]
    if not current:
        raise expired
    return {"status": "on", "already": True, "topics": _names(current)}


async def _start(sub_id: str, record: dict, known: dict, now: datetime) -> dict:
    # The click is a visit: the topics live 30 more days, exactly as long as the subscription
    alive = await st.visit(list(record["topics"]), now)
    topics = {i: topic for i, topic in record["topics"].items() if alive.get(i)}
    if not topics:
        raise errors.digest_link_expired("digest: every topic of the sign-up is gone")
    addr_key, target = st.digest_addr_key(record["hash"]), sub_id
    old = {}
    if is_valid_id(known.get("on")) and known["on"] != sub_id:
        [old] = await _read(st.digest_key(known["on"]))
    started = {**record, "topics": topics, "confirmed_at": st.iso(now), "expires_at": st.iso(now + timedelta(seconds=WATCH_TTL))}
    if old:
        # The old subscription goes on with the new topics: its marks then still say what was sent, also today.
        # The confirmed sign-up only remembers which one it became, for a second click; the address goes at once
        target = known["on"]
        started = {**old, "address": record["address"], "wait": record["wait"], "expires_at": started["expires_at"],
                   "topics": {i: {**old["topics"].get(i, {}), **topic, "sent": old["topics"].get(i, topic)["sent"]} for i, topic in topics.items()}}

    def build(pipe):
        pipe.set(st.digest_key(target), json.dumps(started), xx=True, ex=WATCH_TTL)
        pipe.set(addr_key, json.dumps({"on": target, "pending": None}), ex=WATCH_TTL)
        pipe.zadd(st.DIGESTS, {target: now.timestamp()}, nx=True)
        if old:
            pipe.set(st.digest_key(sub_id), json.dumps({"confirm": record["confirm"], "confirmed_at": st.iso(now), "became": target}),
                     xx=True, keepttl=True)
    if not (await st._transaction("digest start", build))[0]:
        def undo(pipe):                                         # it expired in this very moment
            pipe.delete(addr_key)
            pipe.zrem(st.DIGESTS, target)
        await st._transaction("digest start undo", undo)
        raise errors.digest_link_expired("digest: the sign-up expired while it was confirmed")
    print(f"[INFO] DIGEST {observability.short_hash(target)}: {'changed' if old else 'started'}, {len(topics)} topics.")
    return {"status": "on", "already": False, "topics": _names(started)}


def stop_page(token: str) -> str:
    """Where the stop button is, as a path on this site."""
    return f"/?digest=stop#{token}" if _TOKEN.fullmatch(token) else "/"


async def unsubscribe(token) -> dict:
    """Deletes the address and everything stored with it, a sign-up that waits for its confirmation included. An
    unknown token gets the same answer: stopping twice is a success, and it tells a stranger nothing."""
    if isinstance(token, str) and _TOKEN.fullmatch(token):
        await _remove(_hashed(token))
    return {"status": "off", "message": STOPPED_MESSAGE}


# --- Who gets a digest now ---

def _answer(status: str, remaining: int = 0, reason: str | None = None) -> dict:
    return {"status": status, "remaining": max(0, remaining), "reason": reason, "wait": 0}


def _recap_week(slot: str) -> str | None:
    """The week whose recap belongs in this slot's digest: this one on Sunday evening. On Monday the one before, for
    a recap that failed on Sunday and was written just now. The same weeks as scheduler_service.recap_week, which
    can't be imported here (it imports this module)."""
    day = datetime.strptime(slot[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    if day.weekday() == 6 and slot.endswith("pm"):
        return st.week_of(day)
    return st.week_of(day - timedelta(days=7)) if day.weekday() == 0 else None


async def _recap(watch_id: str, week: str, now: datetime) -> dict | None:
    """The stored recap, or None. A digest without its recap is better than no digest."""
    try:
        recap = await recap_service.read(watch_id, week, now=now)
    except WatchStoreUnavailable:
        raise
    except NotImplementedError:
        return None
    except Exception as e:
        print(f"[WARN] DIGEST: a recap couldn't be read ({type(e).__name__}); the digest goes out without it.")
        return None
    return recap if isinstance(recap, dict) and (recap.get("summary") or recap.get("stories")) else None


def _has_news(count: dict | None, topic: dict) -> bool:
    """count: schedule_store.unread's. Its "up_to" is the newest result the reader hasn't seen; a manual check's
    never counts there."""
    return bool(count and count["items"]) and st.entry_number(count["up_to"]) > topic["sent"]


async def _due(slot: str, now: datetime) -> list[tuple[str, dict]]:
    """
    [(id, record)] of the subscriptions with something to send in this slot, longest wait first, those that failed once last.
    Cleans up on the way: subscriptions that expired, topics that are gone, and the 30 days after a visit.
    """
    ids = [i.decode() if isinstance(i, bytes) else i for i in await st._call("digest list", lambda c: c.zrange(st.DIGESTS, 0, -1))]
    waiting, gone = [], []
    for start in range(0, len(ids), cache_service.BATCH_SIZE):
        batch = ids[start:start + cache_service.BATCH_SIZE]
        keys = [key for i in batch for key in (st.digest_key(i), st.digest_sent_key(slot, i), st.done_key(slot, "digest", i))]
        values = await st._mget(keys, "digest list")
        for n, sub_id in enumerate(batch):
            record = st._load(values[3 * n], {}, "digest record")
            if not record.get("address") or not record.get("topics"):
                gone.append(sub_id)
            elif values[3 * n + 1] is None and int(values[3 * n + 2] or 0) < st.MAX_FAILURES:
                waiting.append((sub_id, record, int(values[3 * n + 2] or 0)))
    if gone:
        await st._call("digest list clean", lambda c: c.zrem(st.DIGESTS, *gone))

    topics = list(dict.fromkeys(i for _, record, _ in waiting for i in record["topics"]))
    counts, visits, recaps, week = {}, {}, {}, _recap_week(slot)
    for start in range(0, len(topics), cache_service.BATCH_SIZE):
        batch = topics[start:start + cache_service.BATCH_SIZE]
        counts.update(await st.unread(batch))
        visits.update(zip(batch, await _read(*(st.visit_key(i) for i in batch))))

    due = []
    for sub_id, record, failures in waiting:
        lost = [i for i in record["topics"] if counts[i] is None and not visits[i]]
        if len(lost) == len(record["topics"]):
            print(f"[INFO] DIGEST {observability.short_hash(sub_id)}: every topic is gone, deleted.")
            await _remove(record["hash"], only=sub_id)
            continue
        last = max((at for i in record["topics"] if (at := st.parse(visits[i].get("last_visit_at")))), default=None)
        until = st.parse(record["expires_at"])
        # Hourly at most, like a visit itself
        longer = last + timedelta(seconds=WATCH_TTL) if last and last + timedelta(seconds=WATCH_TTL) - until > st.VISIT_EVERY else None
        if lost or longer:
            def change(fresh, lost=lost, longer=longer):
                fresh["topics"] = {i: topic for i, topic in fresh["topics"].items() if i not in lost}
                if longer:
                    fresh["expires_at"] = st.iso(longer)
            await _update(sub_id, record["hash"], now, change)
            change(record)
        found = any(_has_news(counts[i], topic) for i, topic in record["topics"].items())
        for i, topic in record["topics"].items() if week and not found else ():
            if topic.get("recap") != week:
                if i not in recaps:
                    recaps[i] = await _recap(i, week, now)
                if found := recaps[i] is not None:
                    break
        if found:
            due.append((failures, sub_id, record))
    return [(sub_id, record) for _, sub_id, record in sorted(due, key=lambda d: d[0])]


# --- Sending (#51) ---

async def send_next(slot: str, now: datetime | None = None) -> dict:
    """
    Sends the next subscriber's digest for this slot: {"status", "remaining", "reason", "wait"}, as run_next's.
    Someone with nothing new gets no message and no mark: a backup run may still find something for them.
    """
    now = now or st.utc_now()
    if not enabled():
        return _answer("finished")
    broken = int((await st._mget([st.done_key(slot, "digest", "setup")], "digest list"))[0] or 0)
    if broken >= st.MAX_FAILURES:
        return _answer("finished")          # the key or the sender is wrong: nobody's message would go out
    due = await _due(slot, now)
    if due and (await _mails_today(now))[0] >= MAILS_PER_DAY:
        print(f"[INFO] DIGEST: {MAILS_PER_DAY} messages today, {len(due)} left for the next digest.")
        return _answer("stopped", len(due), "daily_limit")
    for n, (sub_id, record) in enumerate(due):
        answer = await _send_one(slot, sub_id, record, len(due) - n, now)
        if answer is not None:
            return answer
    return _answer("finished")


async def _send_one(slot: str, sub_id: str, record: dict, remaining: int, now: datetime) -> dict | None:
    """None: nothing was sent and nothing failed (another run has this one, or it was just stopped)."""
    ref, sent_key = observability.short_hash(sub_id), st.digest_sent_key(slot, sub_id)
    try:
        message, marks = await _digest(record, slot, now)
    except WatchStoreUnavailable:
        raise
    except Exception as e:
        # A bug, or a stored result with an unknown shape: this one fails, the others still get theirs
        print(f"[ERROR] DIGEST {ref}: the message couldn't be built: {type(e).__name__}")
        failures = await st.mark_failed(slot, "digest", sub_id, now)
        return _answer("failed", remaining - (failures >= st.MAX_FAILURES))
    if message is None:
        return None
    if not await st._call("digest mark", lambda c: c.set(sent_key, "sent", nx=True, ex=st.DONE_TTL)):
        return None

    async def unmark():
        await st._call("digest unmark", lambda c: c.delete(sent_key))
    try:
        # The last look before sending: stopped or changed in the meantime?
        [fresh] = await _read(st.digest_key(sub_id))
        if {**fresh, "expires_at": None} != {**record, "expires_at": None}:
            await unmark()
            return None if not fresh else _answer("waiting", remaining) | {"wait": 1}
        await _count_mail(now)
    except WatchStoreUnavailable:
        try:
            await unmark()
        except WatchStoreUnavailable as e:
            print(f"[WARN] DIGEST {ref}: not sent, and the mark couldn't be removed; it goes into the next digest: {e}")
        raise

    try:
        await channels.send(record["address"], message)
    except Exception as e:
        kind = e.kind if isinstance(e, ChannelError) else "unknown"
        print(f"[WARN] DIGEST {ref}: not sent: {e if isinstance(e, ChannelError) else type(e).__name__}")
        if kind == "unknown":
            # It may have arrived. The mark stays, so it can't come twice today, and as nothing is noted as
            # sent, the same news is in the next digest
            return _answer("failed", remaining - 1)
        await unmark()
        if kind == "limit":
            return _answer("stopped", remaining, "daily_limit")
        failures = await st.mark_failed(slot, "digest", "setup" if kind == "setup" else sub_id, now)
        if failures < st.MAX_FAILURES:
            return _answer("failed", remaining)
        return _answer("failed", 0 if kind == "setup" else remaining - 1)

    def note(fresh):
        for watch_id, mark in marks.items():
            if watch_id in fresh["topics"]:
                fresh["topics"][watch_id].update(mark)
    try:
        await _update(sub_id, record["hash"], now, note)
        await st._call("digest list", lambda c: c.zadd(st.DIGESTS, {sub_id: now.timestamp()}, xx=True))      # to the back
    except WatchStoreUnavailable as e:
        # It was sent. An error here would only make the timer ask again
        print(f"[WARN] DIGEST {ref}: sent, but not noted; the next digest repeats its news: {e}")
    print(f"[INFO] DIGEST {ref}: sent, {len(marks)} topics, {remaining - 1} left.")
    return _answer("worked", remaining - 1)


# --- The messages (#50) ---
# Everything stored came from news sites or a model, so every text is escaped, every link has to be http(s), and
# a story's HTML (already sanitized for the page) is cut down to what mail apps show. No images, no scripts, and
# no links inside the text: a story's own articles are listed under it.

_EMAIL_TAGS = {"p", "br", "strong", "em", "b", "i", "ul", "ol", "li"}
_LINE_ENDS = re.compile(r"</(?:p|li|h[1-6]|ul|ol|blockquote|pre)>|<br\s*/?>", re.I)
_PAGE = "margin:0 auto;max-width:600px;padding:24px 16px;font-family:Arial,Helvetica,sans-serif;font-size:15px;line-height:1.5;color:#1f2937"
_SMALL = "font-size:13px;color:#6b7280"
_BUTTON = "display:inline-block;padding:10px 18px;border-radius:6px;background:#1d4ed8;color:#ffffff;text-decoration:none"
_LINK = "color:#1d4ed8"


def _line(value, limit: int = 300) -> str:
    """One line of plain text: no line breaks, control or invisible characters. Not escaped yet."""
    text = " ".join("".join(ch if ch >= " " and ch != "\x7f" else " " for ch in T.strip_invisible(str(value or ""))).split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"

def _esc(value, limit: int = 300) -> str:
    return html.escape(_line(value, limit))

def _url(value) -> str | None:
    """An http(s) address, or None."""
    text = str(value or "").strip()
    try:
        parts = urlsplit(text)
        good = parts.scheme.lower() in ("http", "https") and parts.hostname
    except ValueError:
        return None
    return text if good and len(text) <= 2000 and not re.search(r"[\s\x00-\x1f\x7f<>\"]", text) else None

def _date(value) -> str:
    at = st.parse(value)
    return f"{at.day} {at:%b}" if at else ""

def _rich(value) -> str:
    return nh3.clean(str(value or ""), tags=_EMAIL_TAGS, attributes={})

def _plain(value) -> str:
    """A story's HTML as text, a line per paragraph."""
    text = html.unescape(nh3.clean(_LINE_ENDS.sub("\n", str(value or "")), tags=set()))
    return "\n".join(line for part in text.split("\n") if (line := _line(part, 5000)))

def _anchor(url: str, text: str, style: str = _LINK) -> str:
    return f'<a href="{html.escape(url)}" style="{style}">{text}</a>'

def _links(items, limit: int = LINKS_PER_STORY) -> tuple[str, list[str]]:
    """The first articles of a story, as HTML and as lines of text."""
    rows, lines = [], []
    for item in items if isinstance(items, list) else []:
        url = _url(item.get("url"))
        if url is None:
            continue
        title = _line(item.get("title"), 160) or urlsplit(url).hostname
        about = ", ".join(x for x in (_line(item.get("source_name"), 60), _date(item.get("published_at"))) if x)
        rows.append(f'<li>{_anchor(url, html.escape(title))}' + (f' <span style="{_SMALL}">{html.escape(about)}</span>' if about else "") + "</li>")
        lines.append(f"  - {title}" + (f" ({about})" if about else "") + f"\n    {url}")
        if len(rows) == limit:
            break
    return (f'<ul style="margin:4px 0 0;padding-left:20px">{"".join(rows)}</ul>' if rows else ""), lines

def _wrap(title: str, body: str) -> str:
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title></head>'
            f'<body style="margin:0;background:#ffffff"><div style="{_PAGE}">{body}</div></body></html>')


def _confirmation(token: str, topics: int, has_digest: bool) -> dict:
    """Says how many topics, not which: anyone can type an address here, and a topic is text they chose."""
    base, subject = base_url(), "Confirm your daily news digest"
    link = f"{base}/?digest=confirm#{token}"
    count = "1 topic" if topics == 1 else f"{topics} topics"
    lines = [f"Someone, probably you, asked for a daily news digest at this address, with {count}."]
    if has_digest:
        lines.append("You already get a digest. Confirming replaces its topics with the new choice.")
    after = ["The link works for 24 hours. The page it opens has one button to start the digest.",
             "Didn't ask for this? You don't need to do anything. No digest is sent, and the address is deleted after 24 hours.",
             f"Sent by {base}"]
    para = lambda text, style="": f'<p style="margin:0 0 16px;{style}">{html.escape(text)}</p>'
    body = (f'<h1 style="font-size:20px;margin:0 0 16px">{subject}</h1>' + "".join(map(para, lines))
            + f'<p style="margin:0 0 16px">{_anchor(link, "Confirm the digest", _BUTTON)}</p>' + "".join(para(t, _SMALL) for t in after))
    return {"subject": subject, "html": _wrap(subject, body), "text": "\n\n".join([*lines, link, *after]) + "\n", "headers": {}}


def _items(entries: list[dict]) -> list[dict]:
    """The stories and updates of some results, newest result first: {"title", "label", "html", "links"}."""
    out = []
    for entry in reversed(entries):
        result = entry["result"]
        out += [{"title": s.get("title"), "label": "", "html": s.get("summary_html"), "links": s.get("links")}
                for s in result.get("new_stories") or []]
        out += [{"title": u.get("story_title"), "label": "Update: ", "html": u.get("new_facts_html"), "links": u.get("links")}
                for u in result.get("updates") or []]
    return out


def _news_section(topic: str, entries: list[dict], page: str) -> tuple[str, str]:
    """One topic's news as (HTML, text): 5 stories at most, then how many more there are."""
    items = _items(entries)
    rows, lines = [f'<h2 style="font-size:18px;margin:28px 0 8px">{_esc(topic)}</h2>'], [_line(topic).upper(), ""]
    for item in items[:STORIES_PER_TOPIC]:
        title, (links, link_lines) = item["label"] + (_line(item["title"]) or "Untitled story"), _links(item["links"])
        rows.append(f'<div style="margin:0 0 20px"><h3 style="font-size:15px;margin:0 0 4px">{html.escape(title)}</h3>{_rich(item["html"])}{links}</div>')
        lines += ["\n".join(x for x in (f"* {title}", _plain(item["html"]), *link_lines) if x), ""]
    # What the checks said about these texts, e.g. a statement that doesn't match its articles
    notes = dict.fromkeys(n for e in entries for n in e["result"].get("answer_notes") or [] if isinstance(n, str) and n)
    rows += [f'<p style="margin:0 0 12px;{_SMALL}">{_esc(n)}</p>' for n in notes]
    lines += [x for n in notes for x in (f"Note: {_line(n)}", "")]
    more = len(items) - STORIES_PER_TOPIC
    label = f"and {more} more" if more > 0 else "Open this topic"
    rows.append(f'<p style="margin:0">{_anchor(page, label)}</p>')
    lines += [f"{label}: {page}", ""]
    return "".join(rows), "\n".join(lines)


def _recap_section(topic: str, recap: dict, page: str) -> tuple[str, str]:
    """A recap (plan §2.4b) as (HTML, text). Every text in it is plain text."""
    rows, lines = [f'<h2 style="font-size:18px;margin:28px 0 8px">This week: {_esc(topic)}</h2>'], [f"THIS WEEK: {_line(topic).upper()}", ""]
    if summary := _line(recap.get("summary"), 5000):
        rows.append(f'<p style="margin:0 0 12px">{html.escape(summary)}</p>')
        lines += [summary, ""]
    for story in recap.get("stories") or []:
        title = _line(story.get("title"))
        rows.append(f'<h3 style="font-size:15px;margin:12px 0 4px">{html.escape(title)}</h3>')
        lines.append(f"* {title}")
        for step in story.get("developments") or []:
            when, text = _date(step.get("date")), _line(step.get("text"), 2000)
            links, link_lines = _links(step.get("links"))
            rows.append(f'<p style="margin:0 0 8px">{f"<strong>{when}</strong> " if when else ""}{html.escape(text)}</p>{links}')
            lines += [f"  {when}: {text}" if when else f"  {text}", *link_lines]
        lines.append("")
    # What the checks said about the recap, as on the page
    notes = [_line(n) for n in recap.get("answer_notes") or [] if isinstance(n, str) and n]
    rows += [f'<p style="margin:0 0 12px;{_SMALL}">{html.escape(n)}</p>' for n in notes]
    lines += [x for n in notes for x in (f"Note: {n}", "")]
    questions = [q for q in (_line(q, 500) for q in recap.get("open_questions") or []) if q]
    if questions:
        rows.append('<h3 style="font-size:15px;margin:12px 0 4px">Still open</h3><ul style="margin:0;padding-left:20px">'
                    + "".join(f"<li>{html.escape(q)}</li>" for q in questions) + "</ul>")
        lines += ["Still open:", *(f"  - {q}" for q in questions), ""]
    rows.append(f'<p style="margin:12px 0 0">{_anchor(page, "Open this topic")}</p>')
    lines += [f"Open this topic: {page}", ""]
    return "".join(rows), "\n".join(lines)


async def _digest(record: dict, slot: str, now: datetime) -> tuple[dict | None, dict]:
    """(message, marks) for one subscriber, or (None, {}) when there's nothing to send. marks: {topic: {"sent",
    "recap"}}, what to note once it's sent."""
    base, week = base_url(), _recap_week(slot)
    topics, marks, recaps, news = record["topics"], {}, [], []
    counts = await st.unread(list(topics))
    for watch_id, topic in topics.items():
        page = f"{base}/?follow={quote(watch_id, safe='')}&open=1"
        if week and topic.get("recap") != week and (recap := await _recap(watch_id, week, now)):
            recaps.append((topic["query"], _recap_section(topic["query"], recap, page)))
            marks.setdefault(watch_id, {})["recap"] = week
        if _has_news(counts[watch_id], topic):
            entries = [e for e in await st.history(watch_id) if e["unread"] and st.entry_number(e["id"]) > topic["sent"]]
            if _items(entries):
                news.append((topic["query"], _news_section(topic["query"], entries, page)))
                marks.setdefault(watch_id, {})["sent"] = st.entry_number(entries[-1]["id"])
    if not marks:
        return None, {}

    names = [_line(name, 60) for name in dict.fromkeys(name for name, _ in recaps + news)]
    title = "Your week in news" if recaps else "Your news digest"
    subject = f"{title}: {', '.join(names[:2])}" + (f" and {len(names) - 2} more" if len(names) > 2 else "")
    stop = f"{base}/?digest=stop#{record['stop']}"
    day = datetime.strptime(slot[:10], "%Y-%m-%d")
    date = f"{day:%A}, {day.day} {day:%B %Y}"
    foot = ["Summaries are AI-written from the linked articles.",
            "These results stay marked as new on the page until you open them there."]
    body = (f'<h1 style="font-size:20px;margin:0">{title}</h1><p style="margin:0;{_SMALL}">{date}</p>'
            + "".join(section[0] for _, section in recaps + news)
            + f'<hr style="margin:28px 0 12px;border:0;border-top:1px solid #e5e7eb"><p style="margin:0;{_SMALL}">{" ".join(map(html.escape, foot))}<br>'
            + f'{_anchor(base + "/", "Open the page")} &middot; {_anchor(stop, "Stop this digest")}</p>')
    text = "\n".join([title, date, "", *(section[1] for _, section in recaps + news), "--", *foot,
                      f"Open the page: {base}/", f"Stop this digest: {stop}", ""])
    headers = {"List-Unsubscribe": f"<{base}/api/digest/unsubscribe?token={record['stop']}>",
               "List-Unsubscribe-Post": "List-Unsubscribe=One-Click"}
    return {"subject": subject, "html": _wrap(title, body), "text": text, "headers": headers}, marks
