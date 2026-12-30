import asyncio
import os
import re
import secrets

import httpx

# --- Feature 6, Section F: how a message reaches its reader ---
# One file per decision: changing the mail service changes only this one. Email goes through Resend's HTTP
# API, because Render's free plan blocks the mail ports.
#
# What a failure means decides what happens next (digest_service), so every one gets a kind. The question that
# matters most is whether the message can have been sent all the same:
#   refused   Resend answered with an error, or never got the request. Trying again can't send it twice.
#   unclear   the request went out and no usable answer came back ("unknown"). It may be in the reader's inbox.
# After an unclear one the same message is offered once more with the same Idempotency-Key. Resend remembers the
# key for 24 hours: if the first request did get through, it answers as before and sends nothing. Only when the
# second answer is unclear too does the caller hear "unknown".
# A ChannelError never contains the address, or the service's own error text, which can quote it: only the
# status number and Resend's name for the error.

RESEND_URL = "https://api.resend.com/emails"
TIMEOUT_SECONDS = 10
RETRY_WAIT_SECONDS = 1
CONNECT_SECONDS = 5                 # shorter, so that "never got through" isn't mistaken for "no answer"
USER_AGENT = "news-digest/1.0"      # a generic name; some services refuse requests without one

# Resend's names for "the day's (or month's) free messages are used". Its other 429 is the limit per second
_QUOTA_ERRORS = ("daily_quota_exceeded", "monthly_quota_exceeded")
_ERROR_NAME = re.compile(r"[a-z_]{1,40}", re.ASCII)

_transport = None                   # tests put a fake mail service here (httpx.MockTransport)


class ChannelError(Exception):
    """A message wasn't sent. kind: "later" (try again), "address" (this address can't get mail), "setup" (our
    key or sender is wrong), "limit" (the day's free messages are used), "unknown" (no clear answer: it may
    have been sent). The message never contains the address."""

    def __init__(self, kind: str, detail: str = ""):
        super().__init__(f"{kind}: {detail}" if detail else kind)
        self.kind = kind


def use_transport(transport):
    """Tests: every later message goes to this transport instead of the network."""
    global _transport
    _transport = transport


def _setting(name: str) -> str:
    return (os.getenv(name) or "").strip()


def configured() -> bool:
    """Whether DIGEST_CHANNEL and what it needs are set. Read on each call, like the scheduler's token."""
    return _setting("DIGEST_CHANNEL").lower() == "email" and bool(_setting("RESEND_API_KEY") and _setting("DIGEST_FROM"))


def _refusal(response: httpx.Response) -> ChannelError:
    """What an answer other than 2xx means."""
    status = response.status_code
    try:
        body = response.json()
    except ValueError:
        body = None
    body = body if isinstance(body, dict) else {}
    name, text = body.get("name"), body.get("message")
    name = name if isinstance(name, str) and _ERROR_NAME.fullmatch(name) else "no error name"
    detail = f"HTTP {status}, {name}"
    if name in _QUOTA_ERRORS:
        return ChannelError("limit", detail)
    if status in (429, 503):
        return ChannelError("later", detail)
    if status >= 500 or status in (408, 409):
        # A gateway can give up on a request the service still finishes. 409: our first request is still running
        return ChannelError("unknown", detail)
    if status in (400, 422) and isinstance(text, str) and "`to`" in text:
        return ChannelError("address", detail)              # Resend names the field it refuses
    return ChannelError("setup", detail)


async def send(address: str, message: dict):
    """message: {"subject", "html", "text", "headers"}. 10 s at most, twice after an unclear answer. Raises ChannelError."""
    if not configured():
        raise ChannelError("setup", "the channel isn't set up")
    body = {"from": _setting("DIGEST_FROM"), "to": [address], "subject": message["subject"],
            "html": message["html"], "text": message["text"], "headers": message.get("headers") or {}}
    headers = {"Authorization": f"Bearer {_setting('RESEND_API_KEY')}", "User-Agent": USER_AGENT,
               "Idempotency-Key": secrets.token_urlsafe(24)}
    try:
        await _post(body, headers)
    except ChannelError as e:
        if e.kind != "unknown":
            raise
        await asyncio.sleep(RETRY_WAIT_SECONDS)
        try:
            await _post(body, headers)
        except ChannelError as again:
            # Whatever the second answer was, the first request may have been sent
            raise again if again.kind == "unknown" else ChannelError("unknown", f"{e}, then {again}") from None


async def _post(body: dict, headers: dict):
    """One request. Raises ChannelError."""
    try:
        # httpx's own limits are per step (connect, write, each read); the outer one is for all of them
        async with asyncio.timeout(TIMEOUT_SECONDS), httpx.AsyncClient(
                transport=_transport, timeout=httpx.Timeout(TIMEOUT_SECONDS, connect=CONNECT_SECONDS)) as client:
            response = await client.post(RESEND_URL, json=body, headers=headers)
    except (httpx.ConnectError, httpx.ConnectTimeout) as e:
        raise ChannelError("later", type(e).__name__) from None         # it never left this server
    except (httpx.InvalidURL, httpx.LocalProtocolError, UnicodeError) as e:
        # A key or sender with a character that can't be sent. `from None`: the error quotes the header
        raise ChannelError("setup", type(e).__name__) from None
    except (httpx.HTTPError, TimeoutError) as e:
        raise ChannelError("unknown", type(e).__name__) from None
    if not response.is_success:
        raise _refusal(response)
