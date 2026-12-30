import asyncio
import contextlib
import os
import re
import time
import unicodedata
from collections import Counter
from datetime import datetime, timedelta, timezone
import ssl
import certifi
import httpx
from dotenv import load_dotenv
import trafilatura
import lxml.etree
import lxml.html
from bs4 import BeautifulSoup

from services import errors, observability, usage
from services.safety import events, network, privacy
from services.safety.text import drop_scrambled

# Building a TLS context loads the CA bundle, which blocks for ~0.5 s. Build it once
# at import and share it, instead of once per AsyncClient (i.e. per request).
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())

# Load your .env file to get the API key
load_dotenv()
GNEWS_API_KEY = os.getenv("GNEWS_API_KEY")

if not GNEWS_API_KEY:
    print("ERROR: GNEWS_API_KEY not found in .env file. Please add it.")

# GNews free plan: at most 10 articles per request (and a 12-hour delay).
# Asking for more doesn't return more, so ask for exactly what the plan gives.
GNEWS_MAX_ARTICLES = 10

# GNews free plan: at most 1 request per second, or it answers 429. Up to
# MAX_CONCURRENT_BUILDS builds can start together, so GNews requests go one at a time,
# each starting GNEWS_MIN_INTERVAL after the previous one *finished*. Spacing the start
# times wasn't enough (measured: sent 1.1 s apart, still 429), because each request opens
# a new connection and the handshake time varies, so requests can arrive closer together.
# A second or third user waits a second or two instead of getting an error.
GNEWS_MIN_INTERVAL = 1.1      # seconds from the end of one GNews request to the start of the next
_gnews_lock = asyncio.Lock()
_gnews_last_done = 0.0

# Only articles published in the last 48 hours: the app reports on the latest news.
# The free plan's 12-hour delay is not added on top.
NEWS_WINDOW_HOURS = 48

# Shared minimum article length: scraping, clustering and indexing all use this
# so an article is either usable everywhere or nowhere.
MIN_TEXT_LEN = 100

# Headers for scraping article pages. httpx's default User-Agent ("python-httpx/x.y")
# tells news sites the request comes from a script, and many answer 403 "Access Denied".
# A browser User-Agent gets past those simple rules (not JavaScript challenges or paywalls).
SCRAPE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

# Only these pages are parsed; PDFs, images and feeds are skipped
HTML_CONTENT_TYPES = ("text/html", "application/xhtml+xml")

# --- Scrape caps (feature 3, Section L #91) ---
# A page used to be read whole, however big, and up to 10 are read and parsed at once on a 512 MB
# instance: one huge or endless response could take the memory, and a server sending a byte every
# few seconds could hold a build for minutes (the 15 s timeout is per read, not per page).
# Measured on 183 real news pages (L §6): HTML median 322 KB, p99 2.2 MB, largest 4.8 MB (CNN);
# extracted text median 3,138 characters, largest 46,499 (a live blog). So:
MAX_PAGE_BYTES = 6_000_000       # read no more of a page than this; what was read is still parsed
MAX_TEXT_CHARS = 60_000          # an article's text past this is cut at a word boundary
PAGE_DEADLINE_SECONDS = 25.0     # the whole page, from the request to the last byte

def has_enough_text(text) -> bool:
    return bool(text) and len(text) >= MIN_TEXT_LEN

@contextlib.asynccontextmanager
async def _gnews_turn():
    """One GNews request at a time, starting GNEWS_MIN_INTERVAL after the previous one ended."""
    global _gnews_last_done
    async with _gnews_lock:
        wait = _gnews_last_done + GNEWS_MIN_INTERVAL - time.monotonic()
        if wait > 0:
            print(f"[INFO] Waiting {wait:.1f}s for GNews (free plan: 1 request per second).")
            await asyncio.sleep(wait)
        try:
            yield
        finally:
            _gnews_last_done = time.monotonic()   # also after a failed request

def _gnews_time(dt: datetime) -> str:
    """The UTC format GNews expects, e.g. '2026-10-09T10:00:00Z'."""
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def _window_start() -> str:
    """Start of the news window in the UTC format GNews expects, e.g. '2026-10-09T10:00:00Z'."""
    return _gnews_time(datetime.now(timezone.utc) - timedelta(hours=NEWS_WINDOW_HOURS))

# --- Window for "Check for updates" (feature 1) ---
# Measured on the free plan (feature-1 Section A): the newest article GNews returns is never
# less than 12 h old, so a fetch at time T sees articles published up to about T - 12 h.
GNEWS_DELAY_HOURS = 12
# How far back a check may search. Measured: the free plan returns articles 6-7 days old.
# Also how long a followed topic keeps its stories' vectors, so a story older than this
# couldn't be matched anyway. A longer gap is reported to the user instead of searched.
MAX_LOOKBACK_HOURS = 7 * 24

def _as_utc(value) -> datetime:
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)

def check_window(since, now=None) -> dict:
    """
    The search window for a check, given when the previous fetch ran (`since`: V1's build or
    the last check, a datetime or ISO string). The previous fetch saw articles up to about
    since - delay, so this one starts there:

      from       since - delay, rounded DOWN to the hour (so checks in the same hour share one
                 fetch; the extra minutes only re-find articles the seen list already holds).
                 If that is earlier than now - MAX_LOOKBACK_HOURS, the limit rounded UP instead
      to_approx  now - delay: the newest article this fetch can return (not sent to GNews)
      gap_not_covered  {"from", "to"}: the part since the previous fetch that this one can't
                 search (only when the limit applied), else None
    All values are GNews-format UTC strings; "from_hour" ('2026-10-11T13') names the window.
    """
    now = _as_utc(now or datetime.now(timezone.utc))
    previous_end = _as_utc(since) - timedelta(hours=GNEWS_DELAY_HOURS)
    earliest = now - timedelta(hours=MAX_LOOKBACK_HOURS)
    start = previous_end.replace(minute=0, second=0, microsecond=0)
    if start < earliest:
        # Up, not down, so the window never reaches past what the plan was measured to return.
        # Whatever lies between the previous fetch and here is reported, never skipped silently.
        start = earliest.replace(minute=0, second=0, microsecond=0)
        if start < earliest:
            start += timedelta(hours=1)
    gap = None
    if previous_end < start:
        gap = {"from": _gnews_time(previous_end), "to": _gnews_time(start)}
    return {
        "from": _gnews_time(start),
        "from_hour": start.strftime("%Y-%m-%dT%H"),
        "to_approx": _gnews_time(now - timedelta(hours=GNEWS_DELAY_HOURS)),
        "gap_not_covered": gap,
    }

def past_window(window: dict) -> dict:
    """
    A search of days that are over (feature 6 H): {"from", "to", "parts"} in, the same fields as check_window
    out, plus "to_hour" and "searches": the window cut into `parts` equal pieces, [(from, to), ...].

    GNews scores an article the same in every window, so the 10 best of a longer window are always among the
    10 best of its parts: only a search SHORTER than the first one can bring up what that one left out.
    Both ends are widened to the full hour, because the hours name the cached result.
    """
    start = _as_utc(window["from"]).replace(minute=0, second=0, microsecond=0)
    last = _as_utc(window["to"])
    end = last.replace(minute=0, second=0, microsecond=0)
    if end < last:
        end += timedelta(hours=1)
    parts = int(window.get("parts") or 1)
    if end <= start or parts < 1:
        raise ValueError(f"not a window: {window!r}")
    cuts = [start + (end - start) * n / parts for n in range(parts)] + [end]
    return {
        "from": _gnews_time(start),
        "from_hour": start.strftime("%Y-%m-%dT%H"),
        "to_approx": _gnews_time(end),
        "to_hour": end.strftime("%Y-%m-%dT%H"),
        "gap_not_covered": None,
        "searches": [(_gnews_time(a), _gnews_time(b)) for a, b in zip(cuts, cuts[1:])],
    }

class FoundArticles(list):
    """
    A search's articles, plus `total`: how many GNews has for the query and window (its totalArticles; a
    search returns 10 of them at most), None when it didn't say. A list, so every caller that only wants
    the articles stays as it is.
    """
    total: int | None = None

def _found_summary(articles):
    """The GNews span's output: how many, from which outlets, and the titles (no page text)."""
    return {"found": len(articles), "outlets": sorted({a.get("source_name") or "?" for a in articles}),
            "titles": [(a.get("title") or "")[:100] for a in articles]}

# --- The query in GNews's syntax ---
# GNews answers 400 "syntax error" for a word with anything but letters and digits in it, unless the
# word is in quotes: "U.S. economy", "S&P 500", "Moody's", "oil $100" and "floods, landslides" all
# failed (2026-12-24). Only what is sent to GNews changes: the query shown, checked, cached and
# prompted stays as it is.
GNEWS_MAX_QUERY_CHARS = 200
_WORDS = re.compile(r'"[^"]*"|[^\s"]+')      # what the visitor quoted, or a word


def _is_plain(word: str) -> bool:
    """Letters, digits and combining marks (the vowel signs of Hindi, Thai... are marks) need no quotes."""
    return all(unicodedata.category(ch)[0] in "LNM" for ch in word)


def gnews_query(query: str) -> str:
    """
    The query with each word GNews can't parse put in quotes: 'U.S. economy' -> '"U.S." economy'.
    What the visitor quoted, brackets around words, and AND / OR / NOT stay. A sign on its own ("&") is
    dropped. If the quotes would make it too long for GNews, the signs become spaces instead.
    """
    if query.count('"') % 2:
        return query                    # a quote left open: GNews's own error says so

    def convert(quote: bool) -> str:
        def word(match) -> str:
            text = match[0]
            core = text.strip("()")
            if text.startswith('"') or _is_plain(core):
                return text
            before, after = text[:len(text) - len(text.lstrip("()"))], text[len(text.rstrip("()")):]
            kept = core.replace("\\", " ") if quote else "".join(ch if _is_plain(ch) else " " for ch in core)
            kept = " ".join(kept.split())
            if not any(ch.isalnum() for ch in kept):
                return before + after
            return before + (f'"{kept}"' if quote else kept) + after
        return " ".join(_WORDS.sub(word, query).split())

    quoted = convert(True)
    return quoted if len(quoted) <= GNEWS_MAX_QUERY_CHARS else convert(False)


@observability.traced("gnews.search", run_type="tool", inputs=lambda a: {"query": a.get("query"), "from": a.get("window_from"),
                                        **({"to": a["window_to"]} if a.get("window_to") else {})},
                      outputs=_found_summary)
async def fetch_news(query: str, window_from: str | None = None, window_to: str | None = None) -> list[dict]:
    """
    Fetches the article list for a query from GNews: the best matches
    published in the last NEWS_WINDOW_HOURS, best match first. With window_from (a check's
    window, see check_window), the best matches published since then instead; with window_to
    too, up to then (the catch-up's past days, feature 6 H).
    The list also has .total, how many articles GNews has for that window (FoundArticles).
    Returns [] only when GNews answered with no articles. Raises AppError when the
    request fails, so an outage isn't shown to the user as "no news found".
    """
    if not GNEWS_API_KEY:
        raise errors.news_not_configured("GNEWS_API_KEY is not set")

    api_url = "https://gnews.io/api/v4/search"
    params = {
        "q": gnews_query(query),
        "lang": "en",
        "max": GNEWS_MAX_ARTICLES,
        # GNews's default is "publishedAt" (newest first). We can only re-rank the
        # 10 articles it returns, so ask for the 10 that match the query best.
        "sortby": "relevance",
        "from": window_from or _window_start(),
        "token": GNEWS_API_KEY,
    }
    if window_to:
        params["to"] = window_to

    # The day's 100 searches (feature 3 #92): counted before the search is sent; past the limit it isn't sent
    await usage.reserve_gnews_search()
    try:
        async with _gnews_turn(), httpx.AsyncClient(verify=SSL_CONTEXT) as client:
            print(f"[INFO] Fetching real news from GNews for: {privacy.for_log(query)}")
            response = await client.get(api_url, params=params, timeout=10.0)
    except httpx.TransportError as e:   # timeouts, DNS, refused connections
        raise errors.news_unreachable(f"GNews request failed: {type(e).__name__}: {e}") from e
    except httpx.HTTPError as e:        # other request errors (e.g. a broken response)
        raise errors.news_failed(f"GNews request failed: {type(e).__name__}: {e}") from e

    if response.status_code != 200:
        if response.status_code == 403:
            usage.gnews_used_up()
        raise errors.news_http_error(response.status_code, response.text)

    try:
        data = response.json()
    except ValueError as e:
        raise errors.news_failed(f"GNews sent invalid JSON: {response.text[:200]!r}") from e

    articles = FoundArticles()
    total = data.get("totalArticles")
    if isinstance(total, int) and not isinstance(total, bool) and total >= 0:
        articles.total = total
    for item in data.get("articles", []):
        articles.append({
            "title": item.get("title"),
            "url": item.get("url"),
            "snippet": item.get("description"),
            "source_name": item.get("source", {}).get("name"),
            "published_at": item.get("publishedAt"),
        })
    return articles

# --- Hidden page text (feature 3, D #30) ---
# A page can hide text from readers and still have it extracted: an instruction to the AI in a
# display:none block or an aria-hidden element is invisible on the page and plain text to the
# model. Such elements are dropped before extraction. Decided by the HTML's structure (attributes
# and inline styles), never by the words: a reader can't see this text, so it isn't the news they read.
#
# Except a hidden ARTICLE: Indian Express sends its premium article to everyone inside a
# display:none block and shows it with a script (D1 §3). An element with at least
# KEEP_HIDDEN_PARAGRAPHS paragraphs and KEEP_HIDDEN_CHARS characters is kept: dropping it cut that
# article from 1,664 to 340 characters, and its text still goes through the chunk scan (#32).
_HIDDEN_STYLE = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0(?![.\d]*[1-9])|"
                           r"opacity\s*:\s*0(?![.\d]*[1-9])", re.IGNORECASE)
KEEP_HIDDEN_PARAGRAPHS = 2
KEEP_HIDDEN_CHARS = 500


def _is_hidden(element) -> bool:
    return (element.tag == "template" or element.get("hidden") is not None or element.get("aria-hidden") == "true"
            or bool(_HIDDEN_STYLE.search(element.get("style") or "")))


def drop_hidden(doc) -> dict:
    """
    Removes hidden elements and comments from a parsed page (lxml), in place. Returns
    {"dropped": elements, "chars": text removed, "kept_articles": hidden article blocks kept}.
    """
    stats = {"dropped": 0, "chars": 0, "kept_articles": 0}
    for element in doc.xpath('//*[@hidden] | //*[@aria-hidden="true"] | //template | //*[@style]'):
        if not _is_hidden(element) or element.getparent() is None:
            continue                   # visible, the root, or already gone with a hidden parent
        text = element.text_content() or ""
        if len(element.findall(".//p")) >= KEEP_HIDDEN_PARAGRAPHS and len(text.strip()) >= KEEP_HIDDEN_CHARS:
            stats["kept_articles"] += 1
            continue
        stats["dropped"] += 1
        stats["chars"] += len(text)
        element.drop_tree()
    for comment in doc.xpath("//comment()"):
        if comment.getparent() is not None:
            stats["chars"] += len(comment.text or "")
            comment.drop_tree()
    return stats


def _parse(html: str):
    try:
        return lxml.html.fromstring(html)
    except (ValueError, lxml.etree.ParserError):
        return None


def _page_date(doc) -> str | None:
    """
    The page's own publish date (YYYY-MM-DD) from its metadata, for the date check (feature 3 #53).
    trafilatura asks htmldate for the original date (not the last update), never later than today.
    Measured on 72 pages (G §3): 35 ms median, 161 ms at most; the extracted text is the same with or
    without this step. Never raises: a page without a readable date gives None.
    """
    try:
        meta = trafilatura.extract_metadata(doc)
    except Exception:
        return None
    value = getattr(meta, "date", None) if meta is not None else None
    return value if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value) else None


def extract_page(html: str) -> tuple[str | None, str | None]:
    """(article text, the page's own publish date). CPU-bound, so callers run it in a thread."""
    doc = _parse(html)
    page_date = _page_date(doc) if doc is not None else None
    return _extract(html, doc), page_date


def extract_text(html: str):
    """The article body of a page's HTML (extract_page without the date)."""
    return _extract(html, _parse(html))


def _extract(html: str, doc):
    """
    Extracts the article body from a page's HTML. CPU-bound, so callers run it in a thread.
    Hidden elements are dropped first (D #30); the cleaned tree goes to trafilatura as it is,
    without being written back to HTML and parsed again.
    """
    if doc is not None:
        drop_hidden(doc)
    # 1. Try Trafilatura (Clean, Markdown-style extraction)
    full_text = trafilatura.extract(doc if doc is not None else html, include_comments=False, include_tables=False)

    # 2. Fallback: the paragraphs, from the cleaned tree (BeautifulSoup if lxml couldn't parse the page)
    if not full_text:
        if doc is not None:
            paragraphs = [" ".join(p.text_content().split()) for p in doc.iter("p")]
        else:
            # Try to get paragraphs specifically to avoid script/nav noise
            paragraphs = [p.get_text(strip=True) for p in BeautifulSoup(html, 'html.parser').find_all('p')]
        full_text = " ".join(p for p in paragraphs if p)
    return full_text

class ScrapeFailed(Exception):
    """A page was fetched but can't be used. The message is the failure reason shown in the logs."""

def _failure_reason(e: Exception) -> str:
    """
    Groups a scrape failure so the logs show which fix would pay off:
    HTTP errors point to blocking, too little text to paywalls or empty pages.
    ScrapeFailed reasons: "HTTP <code>", "not HTML (<type>)", "too little text", "scrambled text".
    Feature 3 #98: "blocked address (<why>)" from the SSRF guard, "too many redirects" past MAX_REDIRECTS.
    """
    if isinstance(e, ScrapeFailed):
        return str(e)
    if isinstance(e, network.BlockedAddress):
        return f"blocked address ({e.reason})"
    if isinstance(e, httpx.TooManyRedirects):
        return f"too many redirects (over {network.MAX_REDIRECTS})"
    if isinstance(e, (asyncio.TimeoutError, TimeoutError)):
        return f"timeout (page took over {PAGE_DEADLINE_SECONDS:.0f} s)"
    if isinstance(e, httpx.TimeoutException):
        return "timeout"
    if isinstance(e, httpx.TransportError):
        return "connection error"
    return f"other: {type(e).__name__}"

def cap_text(text: str | None, limit: int = MAX_TEXT_CHARS) -> tuple[str | None, bool]:
    """(the text cut to `limit` characters at the last space before it, whether it was cut)."""
    if not text or len(text) <= limit:
        return text, False
    cut = text[:limit]
    space = cut.rfind(" ", limit - 2000)
    return (cut[:space] if space > 0 else cut).rstrip(), True


async def read_capped(response: httpx.Response, limit: int = MAX_PAGE_BYTES) -> tuple[bytes, bool]:
    """A streamed response's body, at most `limit` bytes: (body, whether the page was longer)."""
    parts, size = [], 0
    async for chunk in response.aiter_bytes():
        if size + len(chunk) > limit:
            parts.append(chunk[:limit - size])
            return b"".join(parts), True
        parts.append(chunk)
        size += len(chunk)
    return b"".join(parts), False


async def _read_page(client: httpx.AsyncClient, url: str, seen: dict) -> dict:
    """The page's text and provenance. Raises ScrapeFailed (or httpx's errors) for a page that can't be used."""
    async with client.stream("GET", url, timeout=15.0, follow_redirects=True) as response:
        seen["http_status"] = response.status_code

        # Check before reading the body: an error page ("Access Denied", "404 Not Found") can have
        # enough text to pass as an article, and would then be cached, embedded and indexed.
        # The status is the final one, after redirects. A PDF or video isn't downloaded at all.
        if response.status_code != 200:
            raise ScrapeFailed(f"HTTP {response.status_code}")
        content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
        if content_type and content_type not in HTML_CONTENT_TYPES:
            raise ScrapeFailed(f"not HTML ({content_type})")
        body, html_cut = await read_capped(response)
        # As response.text decodes: the charset from the headers, else the client's default (UTF-8)
        html = body.decode(response.encoding or "utf-8", errors="replace")
        final_url = str(response.url)

    # Parsing runs in a thread so the event loop keeps serving other requests
    full_text, page_date = await asyncio.to_thread(extract_page, html)
    # Subscriber-only paragraphs sent scrambled: a model can read them, no check can (feature 3 J §4.3)
    full_text, scrambled = await asyncio.to_thread(drop_scrambled, full_text)
    full_text, text_cut = cap_text(full_text)
    if scrambled and not has_enough_text(full_text):
        raise ScrapeFailed("scrambled text")
    if not has_enough_text(full_text):
        raise ScrapeFailed("too little text")
    cut = [*([f"page over {MAX_PAGE_BYTES // 1_000_000} MB: the first {MAX_PAGE_BYTES // 1_000_000} MB read"] if html_cut else []),
           *([f"text over {MAX_TEXT_CHARS:,} characters: cut"] if text_cut else []),
           *([f"{scrambled} scrambled paragraph{'s' if scrambled != 1 else ''} dropped"] if scrambled else [])]
    if cut:
        print(f"[INFO] Scrape cap: {'; '.join(cut)}: {url}")
    return {
        "url": url,
        "full_text": full_text,
        "status": "success",
        "http_status": seen["http_status"],
        "reason": None,
        "cut": "; ".join(cut) or None,
        # Provenance (feature 3 #50, #51, #53): where the page ended up after redirects, when it
        # was read, and the date the page gives itself
        "final_url": final_url,
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "page_date": page_date,
    }


@observability.traced("scrape", run_type="tool", inputs=lambda a: {"url": a["url"]},
                      outputs=lambda r: {"status": r["status"], "http_status": r["http_status"], "reason": r["reason"],
                                         "chars": len(r["full_text"] or ""), **({"cut": r["cut"]} if r.get("cut") else {})})
async def fetch_one_article(client: httpx.AsyncClient, url: str) -> dict:
    """
    Asynchronously fetches and scrapes a single article using Trafilatura for clean text.
    Returns status "success" or "failed"; a failed page carries the reason it failed.
    At most MAX_PAGE_BYTES are read, in at most PAGE_DEADLINE_SECONDS, and the text is capped (#91).
    """
    seen = {"http_status": None}
    try:
        return await asyncio.wait_for(_read_page(client, url, seen), PAGE_DEADLINE_SECONDS)
    except Exception as e:
        reason = _failure_reason(e)
        print(f"[WARN] Scrape failed ({reason}): {url}")
        if isinstance(e, network.BlockedAddress):
            # Feature 3 #98: on the scrape's span and in the log, so an attempt shows on the dashboards (O)
            events.record(events.SafetyEvent(check="ssrf", verdict="block", mode="enforce", where="scrape", score=None,
                                             threshold=None, engine="code", ms=0.0, label=e.reason, enforced=True))
        return {
            "url": url,
            "full_text": None,
            "status": "failed",
            "http_status": seen["http_status"],
            "reason": reason,
        }

def _scrape_summary(results: list[dict]) -> str:
    """'Scrape: 7 tried, 5 succeeded (71%). Failed: timeout x1, too little text x1.'"""
    tried = len(results)
    succeeded = sum(res['status'] == 'success' for res in results)
    summary = f"Scrape: {tried} tried, {succeeded} succeeded ({succeeded / tried:.0%})."

    reasons = Counter(res['reason'] for res in results if res['status'] == 'failed')
    if reasons:
        summary += " Failed: " + ", ".join(f"{reason} x{n}" for reason, n in reasons.most_common()) + "."
    return summary

async def scrape_results(urls: list[str]) -> list[dict]:
    """
    Scrapes the given URLs in parallel and returns one result per URL, failures included.
    """
    if not urls:
        return []

    # Feature 3 #98: every hop is checked (check_request) and every connection goes only to a public
    # address that was checked when its name was resolved (guarded_transport); at most 5 redirects
    limits = httpx.Limits(max_connections=20)
    async with httpx.AsyncClient(verify=SSL_CONTEXT, headers=SCRAPE_HEADERS, limits=limits,
                                 transport=network.guarded_transport(SSL_CONTEXT, limits),
                                 max_redirects=network.MAX_REDIRECTS,
                                 event_hooks={"request": [network.check_request]}) as client:
        print(f"[INFO] Starting parallel scrape for {len(urls)} articles...")
        results = await asyncio.gather(*(fetch_one_article(client, url) for url in urls))

    print(f"[INFO] {_scrape_summary(results)}")
    return results

async def scrape_pages(urls: list[str]) -> dict[str, dict]:
    """
    Scrapes the given URLs in parallel.
    Returns {url: record} for the pages that yielded enough text; failed pages are left out. A record
    is what cache_service stores: {"text", "final_url", "fetched_at", "page_date"} (feature 3 #50).
    The pipeline calls this only for URLs whose text isn't already cached.
    """
    results = await scrape_results(urls)
    return {res['url']: {"text": res['full_text'], "final_url": res.get('final_url'), "fetched_at": res.get('fetched_at'),
                         "page_date": res.get('page_date')}
            for res in results if res['status'] == 'success'}