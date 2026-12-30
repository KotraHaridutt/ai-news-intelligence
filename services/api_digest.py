import logging
import re

from fastapi import APIRouter, Request
from fastapi.responses import RedirectResponse

from services import digest_service, errors
from services.cache_service import WatchStoreUnavailable

# --- Feature 6, Section F: the digest's routes, /api/digest* ---
# server.py includes this router. Redis and one email at most: no GNews or Gemini call, and no trace, because
# a trace would hold the address. The answers are fixed in feature-6-plan.md §2.4c.

router = APIRouter()

_TOKEN_IN_URL = re.compile(r"(/api/digest/unsubscribe\?\S*?\btoken=)[^&\s]+")


class _HideToken(logging.Filter):
    """A mail app's one-click address has the token in its query, and uvicorn logs the whole address of every
    request. The page's own links carry it after "#", which a browser never sends."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            record.args = tuple(_TOKEN_IN_URL.sub(r"\1[hidden]", a) if isinstance(a, str) else a for a in record.args)
        return True

logging.getLogger("uvicorn.access").addFilter(_HideToken())


async def _body(request: Request) -> dict:
    """The JSON body, or {}. Read here, not declared as a model: FastAPI's error for a wrong body quotes the
    body, address included, and server.py logs it."""
    try:
        body = await request.json()
    except (ValueError, RecursionError):
        return {}
    return body if isinstance(body, dict) else {}


def _unavailable(e: WatchStoreUnavailable) -> errors.AppError:
    return errors.digest_unavailable(f"digest: {e}")


@router.get("/api/digest/status")
async def digest_status():
    """Whether the page offers the sign-up. Settings only, so it works while Redis is down."""
    return {"enabled": digest_service.enabled()}


@router.post("/api/digest")
async def digest_sign_up(request: Request):
    """{"address", "watch_ids"}: sends the confirmation. The same answer for a new and a known address."""
    body = await _body(request)
    try:
        return await digest_service.subscribe(body.get("address"), body.get("watch_ids"))
    except WatchStoreUnavailable as e:
        raise _unavailable(e) from e


@router.post("/api/digest/confirm")
async def digest_confirm(request: Request):
    """{"token"}: starts the digest. A POST, because mail scanners open every link in an email."""
    body = await _body(request)
    try:
        return await digest_service.confirm(body.get("token"))
    except WatchStoreUnavailable as e:
        raise _unavailable(e) from e


@router.post("/api/digest/unsubscribe")
async def digest_unsubscribe(request: Request):
    """The page sends {"token"}. A mail app's own button sends the token in the address, with a form that says
    nothing more (RFC 8058), so the form isn't read."""
    token = request.query_params.get("token") or (await _body(request)).get("token")
    try:
        return await digest_service.unsubscribe(token)
    except WatchStoreUnavailable as e:
        raise errors.digest_not_stopped(f"digest: {e}") from e


@router.get("/api/digest/unsubscribe")
async def digest_unsubscribe_page(token: str = ""):
    """Older mail apps open the one-click address in a browser instead. Changes nothing: it leads to the page
    with the stop button, where the email's own link goes too."""
    return RedirectResponse(digest_service.stop_page(token), status_code=303)
