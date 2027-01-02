import os
import asyncio
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from itertools import zip_longest

from services import cache_service, errors, observability
from services.news_fetcher import GNEWS_MAX_ARTICLES, fetch_news, scrape_pages, check_window, past_window
from services.clustering_service import group_by_theme
from services.rag_service import build_vector_store, get_vectors, get_query_vector
from services.safety import limits, provenance
from services.selection_service import (
    cosine_similarities, promote_unique, choose_articles, build_related_links, selection_report, count_reports,
)

# Article fields stored in the articles: cache entry. No full_text: page text
# lives once per URL under page: keys and is re-attached on a cache hit.
# 'indexed' marks the articles the choose step picked for the FAISS index, so a hit
# rebuilds the same index as the miss did. 'unique' and 'similarity' record why.
# Feature 3 G: 'independent_reports' (#52) and the date check's result (#53) are kept too, so a hit
# shows the model the same source lines; the page's provenance is in its page record (#50).
ARTICLE_META_FIELDS = ("url", "title", "source_name", "published_at", "theme_id", "indexed", "unique", "similarity",
                       "independent_reports", "date_note", "gnews_published_at")
# What a check keeps of an article it found but couldn't read (blocked, paywalled, timed out)
UNREADABLE_FIELDS = ("url", "title", "source_name", "published_at")

# --- Single-flight ---
# One build per normalized query at a time in this process. Later identical
# requests await the same task instead of starting their own build.
# Keys: the normalized query for a report build, ("since", from_hour, query) for a check,
# ("since", from_hour, to_hour, query) for a catch-up.
_inflight: dict[str | tuple, asyncio.Task] = {}
# Which trace started each running build: a request that joins it links to that trace (#24)
_started_by: dict[str | tuple, dict | None] = {}

# --- Build limit ---
# At most this many full builds (GNews + scrape + embed + index) run at once.
# Different queries beyond the limit wait in line, which bounds memory on a
# 512 MB instance and the burst of Gemini embedding calls. Cache hits don't wait.
MAX_CONCURRENT_BUILDS = max(1, int(os.getenv("MAX_CONCURRENT_BUILDS", "3")))
_build_slots = asyncio.Semaphore(MAX_CONCURRENT_BUILDS)
# Queue cap (feature 3 #90): past this many builds waiting for a slot, the next one is refused at once
# with 503 "busy, try in a minute" (Retry-After 30) instead of piling up. A build takes 10-25 s, so a
# full queue of 6 behind 3 running is about a minute of waiting already. Joining a running build of
# the same topic and cache hits never wait, so they're never refused.
MAX_QUEUED_BUILDS = max(0, int(os.getenv("MAX_QUEUED_BUILDS", "6")))
_waiting = {"builds": 0}


@asynccontextmanager
async def _build_slot(label: str):
    """One of the MAX_CONCURRENT_BUILDS slots, or errors.server_busy when the queue is full."""
    if _build_slots.locked():
        if _waiting["builds"] >= MAX_QUEUED_BUILDS:
            observability.annotate(refused="build queue full")
            raise errors.server_busy(f"{_waiting['builds']} builds already waiting for {MAX_CONCURRENT_BUILDS} slots "
                                     f"(cap {MAX_QUEUED_BUILDS}): {label} refused")
        print(f"[INFO] All {MAX_CONCURRENT_BUILDS} build slots busy. {label} is waiting "
              f"({_waiting['builds'] + 1} waiting).")
    _waiting["builds"] += 1
    try:
        await _build_slots.acquire()
    finally:
        _waiting["builds"] -= 1
    try:
        yield
    finally:
        _build_slots.release()


# --- Span summaries (feature 2, Section C) ---
# What a span records of a build: counts and names, never page text, vectors or the index.

def _summary(data) -> dict:
    if data is None:
        return {"result": None}
    out = {"articles": len(data.get("articles", []))}
    if "vector_store" in data:
        out["indexed"] = sum(1 for a in data["articles"] if a.get("indexed", True))
        out["chunks"] = data["vector_store"].index.ntotal if data["vector_store"] is not None else 0
        out["related_links"] = len(data.get("related_links", []))
    if "unreadable" in data:
        out.update(found=data.get("articles_found"), unreadable=len(data["unreadable"]), window=data.get("window"))
    out["built_at"] = data.get("built_at")
    return out

def _articles_in(args, name="articles"):
    return {"articles": len(args.get(name) or [])}


def build_time() -> str:
    """
    When a build ran, e.g. '2026-10-13T03:16:33.512+00:00'. It names the build: an answer
    records the built_at of the build it came from, so Follow can tell whether the article
    list it would save is still the one that answer was written from (feature 1).
    Milliseconds, so two builds of one topic can't share a value.
    """
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


async def get_pipeline_data(query: str, since=None, window: dict | None = None):
    """
    Returns {"articles", "vector_store", "related_links", "built_at"} for a query, with a built index.
    built_at is None for a cache entry written before feature 1 (it had no built_at).
    Raises AppError (with the status and message the user sees) when no index can be
    built: GNews failed, no news in the window, no readable page, or Gemini failed.
    Every request waiting on the same build gets the same error.

    With `since` (when the previous fetch ran: V1's build or the last check), the build for a
    "Check for updates" instead: see _build_since for what it returns. No index, and an empty
    window or unreadable pages are results, not errors.

    With `window` ({"from", "to", "parts"}, feature 6 H) it is that same build for past days, whatever
    `since` says: `parts` searches, joined. One request like any other, so one slot and one cached result.
    """
    key = cache_service.normalize_query(query)
    # GNews gets the query as the user typed it (whitespace tidied), so search operators
    # like AND/OR/NOT reach it unchanged; only the cache key is lowercased.
    search_query = " ".join(query.split())

    kind = "catch_up" if window is not None else "report" if since is None else "check"
    if kind == "report":
        flight, label = key, f"'{key}'"
        start = lambda: _load_or_build(key, search_query)
    else:
        window = check_window(since) if window is None else past_window(window)
        # The end is part of the key: a catch-up must never join a check that starts in the same hour
        flight = ("since", *(window[k] for k in ("from_hour", "to_hour") if k in window), key)
        label = _window_label(key, window)
        start = lambda: _load_or_build_since(key, search_query, window)

    async with observability.span("pipeline", inputs={"query": key, "since": since} if kind != "catch_up" else
                                  {"query": key, "from": window["from"], "to": window["to_approx"]},
                                  metadata={"kind": kind}) as run:
        wait_start = time.time()
        for attempt in range(2):
            task = _inflight.get(flight)
            if task is None:
                # Created inside this span, so the build's own spans are traced under this request
                task = asyncio.create_task(start())
                _inflight[flight] = task
                _started_by[flight] = observability.current_trace()
                task.add_done_callback(lambda t: _on_task_done(flight, t))
            else:
                print(f"[INFO] Joining in-flight build for {label}")
                # The build's spans are in the trace of the request that started it: link to it (#24)
                started = _started_by.get(flight) or {}
                run.add_tags(["joined_shared_build"])
                run.add_metadata({"joined": True, "build_trace_id": started.get("trace_id"), "build_ref": started.get("ref")})

            # shield: if this request is cancelled, the build keeps running for the others
            try:
                data = await asyncio.shield(task)
                break
            except asyncio.CancelledError:
                run.add_metadata({"note": "this request was cancelled; the shared build kept running for the others"})
                raise
            except errors.AppError as e:
                # The build was refused for the visitor who started it (their fresh-build limit, L #87).
                # Someone else who joined it isn't over any limit: they start the build themselves, once.
                blocked = getattr(e, "client", None)
                if attempt == 0 and blocked is not None and blocked != limits.current_client():
                    run.add_metadata({"note": "the shared build was refused for another visitor's limit; built again"})
                    continue
                raise
        run.add_metadata({"waited_s": round(time.time() - wait_start, 2)})
        if kind != "report":
            # Requests in the same hour share the fetch, but the part a long gap couldn't
            # search depends on each request's own `since`
            data = {**data, "window": {**data["window"], "gap_not_covered": window["gap_not_covered"]}}
        run.add_outputs(_summary(data))
        return data


def _on_task_done(key, task: asyncio.Task):
    if _inflight.get(key) is task:
        del _inflight[key]
        _started_by.pop(key, None)
    # Mark the exception as retrieved so an error with no waiters left isn't logged as "never retrieved"
    if not task.cancelled():
        task.exception()


@observability.traced("cache_or_build", outputs=_summary)
async def _load_or_build(key: str, search_query: str):
    start_time = time.time()

    cached = await cache_service.get_articles(key)
    if cached is not None and not cached.get("built_at"):
        # Written before builds had a built_at (feature 1). A report from it could never be
        # followed (Follow would say "more than 2 hours old" about a fresh report), so it is
        # rebuilt once. Only in the first 2 h after the deploy; page text and vectors are reused.
        print(f"[INFO] Cache entry for '{key}' has no built_at (written before feature 1). Rebuilding it.")
        cached = None
    if cached is not None:
        data = await _rebuild_from_cache(cached)
        if data is not None:
            observability.annotate(path="cache_hit")
            observability.add_totals(articles_cache="hit")
            print(f"[INFO] Cache HIT for '{key}': index rebuilt in {time.time() - start_time:.2f}s")
            return data
        observability.annotate(path="cache_unusable_full_build")
        observability.add_totals(articles_cache="unusable")
        print(f"[WARN] Cache entry for '{key}' couldn't be rebuilt. Running the full pipeline.")
    else:
        observability.annotate(path="cache_miss_full_build")
        observability.add_totals(articles_cache="miss")
        print(f"[INFO] Cache MISS for '{key}'. Running the full pipeline.")

    # A fresh build: the visitor's per-minute fresh-build limit (feature 3 #87), then a slot (#90)
    await limits.check_build(f"'{key}'")
    wait_start = time.time()
    async with _build_slot(f"'{key}'"):
        waited = time.time() - wait_start
        observability.annotate(waited_for_build_slot_s=round(waited, 2))
        data = await _build(key, search_query)
    print(f"[INFO] Pipeline for '{key}' finished in {time.time() - start_time:.2f}s (waited {waited:.2f}s for a build slot)")
    return data


async def _screen(articles) -> tuple[list, dict]:
    """
    Feature 3 #54, #55: the articles a build may use, and {url: why} for the others: a site in
    SAFETY_BLOCKED_DOMAINS (by the URL GNews listed; the site a redirect ends on is checked after the
    scrape), or a URL scripts/purge_url.py removed as poisoned. Neither is ever scraped.
    """
    excluded = {a['url']: f"blocked domain {d}" for a in articles if (d := provenance.blocked_by(a['url']))}
    rest = list(dict.fromkeys(a['url'] for a in articles if a['url'] not in excluded))
    for url in await cache_service.get_purged(rest) if rest else ():
        excluded[url] = "purged"
    if excluded:
        print(f"[INFO] Left out {len(excluded)} article(s): " + "; ".join(f"{why}: {url}" for url, why in excluded.items()))
        observability.add_totals(articles_left_out=len(excluded))
    return [a for a in articles if a['url'] not in excluded], excluded


def _check_provenance(articles) -> dict:
    """
    #51, #53 on articles that have their page: redirects to another site and the date check, each
    recorded on the span and in the log. Sites blocked after a redirect are dropped (#54). Returns
    {"articles": the ones kept, "redirected", "dates", "blocked_after_redirect"}.
    """
    now = datetime.now(timezone.utc)
    kept, redirected, dates, blocked = [], [], [], []
    for article in articles:
        if article.get("redirected"):
            redirected.append({"url": article['url'], "listed": article.get("listed_site"), "read_from": article.get("site")})
            print(f"[WARN] Redirect to another site: {article['url']} was listed on {article.get('listed_site')} "
                  f"and read from {article.get('site')}")
        domain = provenance.blocked_by(article.get("final_url"))
        if domain:
            blocked.append({"url": article['url'], "domain": domain})
            print(f"[INFO] Left out {article['url']}: it redirects to blocked domain {domain}")
            continue
        note = provenance.check_date(article, now)
        if note:
            dates.append({"url": article['url'], "note": note})
            print(f"[WARN] Date check: {article['url']}: {note}")
        kept.append(article)
    return {"articles": kept, "redirected": redirected, "dates": dates, "blocked_after_redirect": blocked}


@observability.traced("pages", inputs=_articles_in, outputs=lambda with_text: {"with_text": len(with_text)})
async def _attach_pages(articles, scrape: bool = True):
    """
    Reads page texts from the cache, scrapes only the URLs that aren't cached,
    caches the newly scraped ones and returns copies of the articles that have text.
    scrape=False (a question about a report, feature 7): cached pages only.
    Feature 3 G: blocked sites and purged URLs are left out first (#54, #55); each copy carries its
    page's provenance (#50: final URL, site, fetch time, text hash, the page's own date), and the
    redirect (#51) and date (#53) checks run on it.
    """
    articles, _ = await _screen(articles)
    urls = list(dict.fromkeys(article['url'] for article in articles))
    pages = await cache_service.get_page_records(urls) if urls else {}

    to_scrape = [url for url in urls if url not in pages] if scrape else []
    scraped = {}
    if to_scrape:
        # A scrape gives records; a page's text alone (an older caller or a test) is a record without provenance
        scraped = {url: cache_service.page_record(value) for url, value in (await scrape_pages(to_scrape)).items()}
        await cache_service.set_page_records(scraped)
        pages.update(scraped)
    observability.annotate(urls=len(urls), from_cache=len(urls) - len(to_scrape), scraped=len(to_scrape), scrape_ok=len(scraped))
    observability.add_totals(pages_from_cache=len(urls) - len(to_scrape), pages_scraped=len(to_scrape))
    print(f"[INFO] Pages: {len(urls)} URLs, {len(urls) - len(to_scrape)} from cache, "
          f"{len(to_scrape)} to scrape, {len(scraped)} succeeded.")

    checked = _check_provenance([provenance.with_page(article, pages[article['url']])
                                 for article in articles if article['url'] in pages])
    observability.annotate(provenance={key: value for key, value in checked.items() if key != "articles"})
    observability.add_totals(redirected_pages=len(checked["redirected"]), date_flags=len(checked["dates"]))
    return checked["articles"]


@observability.traced("rebuild_from_cache", inputs=lambda a: {"articles": len(a["cached"].get("articles", []))},
                      outputs=_summary)
async def _rebuild_from_cache(cached, scrape: bool = True):
    """
    Hit path: cached article list -> page texts -> chunk -> cached vectors -> FAISS.
    Returns None if none of the cached articles has text any more, so the caller falls
    back to a full build. Raises AppError if Gemini fails.
    """
    articles = cached.get("articles", [])
    # A site blocked or a URL purged after this list was cached is left out of the index and the links (#54, #55)
    _, excluded = await _screen(articles)
    indexed = [article for article in articles if article.get("indexed", True) and article['url'] not in excluded]

    with_text = await _attach_pages(indexed) if scrape else await _attach_pages(indexed, scrape=False)
    if len(with_text) < len(indexed):
        print(f"[WARN] {len(indexed) - len(with_text)} cached article(s) "
              f"{'could not be re-scraped' if scrape else 'have no cached page'} and are left out of the index.")

    # If Gemini fails this raises AppError and there is no fallback: a full build would
    # need Gemini too, and would spend a GNews request (free plan: 1/s, 100/day) on the way.
    vector_store = await build_vector_store(with_text)
    if vector_store is None:
        return None

    return {
        "articles": [article for article in articles if article['url'] not in excluded],
        "vector_store": vector_store,
        "related_links": [link for link in cached.get("related_links", [])
                          if link.get("url") not in excluded and not provenance.blocked_by(link.get("url"))],
        "built_at": cached.get("built_at"),
    }


async def cached_report(query: str, built_at: str | None) -> dict | None:
    """
    The articles and index a report was written from, for a question about it (feature 7), or None when they're
    gone: the list expired (2 h), or the topic was built again since, so the report on the page came from other
    articles. Redis only: never a news search, never a scrape. Raises cache_service.WatchStoreUnavailable when
    Redis can't be read (an outage isn't an expired report), AppError if Gemini must embed a chunk and fails.
    """
    cached = await cache_service.get_articles(cache_service.normalize_query(query), strict=True)
    if cached is None or not built_at or cached.get("built_at") != built_at:
        return None
    return await _rebuild_from_cache(cached, scrape=False)


@observability.traced("full_build", outputs=_summary)
async def _build(key: str, search_query: str):
    """
    Miss path: GNews -> page texts (cache, then scrape) -> article vectors -> group
    -> rank + choose -> related links -> chunk -> chunk vectors -> FAISS.
    Cached only if it fully succeeded. Raises AppError for every failure the user
    should see; raising also skips the cache write.
    """
    built_at = build_time()

    # 1. Fetch the article list (fetch_news raises AppError if GNews fails)
    found = await fetch_news(search_query)
    if not found:
        raise errors.no_recent_news(search_query)

    # GNews can list the same URL twice; keep the first
    found = _unique_by_url(found)
    # Blocked sites and purged URLs (feature 3 #54, #55): when nothing else is left, it's "no news"
    # for this app, not "pages couldn't be read"
    found, _ = await _screen(found)
    if not found:
        raise errors.no_recent_news(search_query)

    # 2. Page texts: cached ones first, scrape only the rest
    articles = await _attach_pages(found)
    if not articles:
        raise errors.no_readable_pages(search_query, len(found))

    # 3. Group duplicates
    try:
        article_vectors = await get_vectors([article['full_text'] for article in articles])
    except Exception as e:
        print(f"[ERROR] Failed to embed articles for clustering: {e}")
        article_vectors = None

    # 3-4. Group, rank + choose (gap_1): which articles reach the index and the Related Links
    clustering_ok, ranking_ok, related_links = await _group_and_choose(key, f"'{key}'", articles, article_vectors)

    # 5. Index only the chosen articles (raises AppError if Gemini fails)
    vector_store = await build_vector_store([article for article in articles if article['indexed']])
    if vector_store is None:
        # Only when no chosen article yields a chunk, i.e. no usable text
        raise errors.no_readable_pages(search_query, len(found))

    # 6. Cache only a complete, successful build. Page and vector keys written
    #    above stay either way: that content is valid and the next build reuses it.
    if clustering_ok and ranking_ok:
        await cache_service.set_articles(key, {
            "articles": [{field: article.get(field) for field in ARTICLE_META_FIELDS} for article in articles],
            "related_links": related_links,
            "built_at": built_at,
        })
    else:
        print(f"[WARN] Build for '{key}' not cached (clustering ok: {clustering_ok}, ranking ok: {ranking_ok}).")

    return {
        "articles": articles,
        "vector_store": vector_store,
        "related_links": related_links,
        "built_at": built_at,
    }


def _unique_by_url(found):
    unique = {}
    for article in found:
        unique.setdefault(article['url'], article)
    return list(unique.values())


@observability.traced("group_and_choose", inputs=lambda a: {"articles": len(a["articles"]), "have_vectors": a["article_vectors"] is not None},
                      outputs=lambda r: {"clustering_ok": r[0], "ranking_ok": r[1], "related_links": len(r[2])})
async def _group_and_choose(key: str, label: str, articles, article_vectors):
    """
    Steps 3-4 of a build, shared by report builds and checks: group duplicates (DBSCAN),
    rank by query relevance, keep at most 2 articles per group (sets theme_id, unique,
    indexed and similarity on each article, in place). Returns (clustering_ok, ranking_ok,
    related_links). Without article vectors grouping fails, and every article is indexed.
    """
    # DBSCAN is CPU work: run it in a thread so the event loop stays free
    clustering_ok = await asyncio.to_thread(group_by_theme, articles, article_vectors)

    similarities, ranking_ok = None, False
    if clustering_ok:
        try:
            query_vector = await get_query_vector(key)
            similarities = cosine_similarities(article_vectors, query_vector)
            ranking_ok = True
        except Exception as e:
            print(f"[ERROR] Failed to embed the query for ranking: {e}. Ranking by GNews relevance order.")
        promote_unique(articles, similarities)
        choose_articles(articles, article_vectors, similarities)
        # Feature 3 #52: independent reports per story, for each chunk's source line
        count_reports(articles, article_vectors)
        related_links = build_related_links(articles, similarities)
        print(f"[INFO] Selection for {label}: " + "\n".join(selection_report(articles, similarities)))
    else:
        # Grouping failed, so duplicates can't be told apart: index everything, no Related Links
        for article in articles:
            article['indexed'], article['unique'], article['independent_reports'] = True, False, None
        related_links = []
    for i, article in enumerate(articles):
        article['similarity'] = round(similarities[i], 4) if similarities else None
    observability.annotate(groups=len({a.get('theme_id') for a in articles if a.get('theme_id', -1) != -1}),
                           indexed=sum(1 for a in articles if a.get('indexed')),
                           unique=sum(1 for a in articles if a.get('unique')))
    return clustering_ok, ranking_ok, related_links


# --- Builds for "Check for updates" (feature 1) ---
# A check needs the articles published since the previous fetch, their page text and their
# article vectors (to compare with the stories already seen), grouped and chosen like a
# report build. It needs no FAISS index: the fact check reads the chosen articles' first
# chunks directly, so building one would only spend embedding calls on chunks.

def _window_label(key: str, window: dict) -> str:
    return f"'{key}' since {window['from']}" + (f" to {window['to_approx']}" if "to_hour" in window else "")


async def _search(search_query: str, window: dict) -> tuple[list, int | None]:
    """
    (the window's articles, how many GNews has for it). A check is one search with no end, exactly as
    before feature 6. A catch-up has several ("searches"): joined with each one's best match first, because
    the order is the fallback ranking. If one fails, all fail: half a day would be marked as done.
    """
    if not window.get("searches"):
        found = await fetch_news(search_query, window_from=window["from"])
        return _unique_by_url(found), getattr(found, "total", None)
    parts = [await fetch_news(search_query, window_from=start, window_to=end) for start, end in window["searches"]]
    # No total: it is what the next catch-up picks a day by, and a catch-up isn't a day's check
    return _unique_by_url([article for row in zip_longest(*parts) for article in row if article is not None]), None


def _pick(article, fields):
    return {field: article.get(field) for field in fields}


async def _article_vectors(articles):
    """Article vectors, read from the 7-day cache first. A check can't compare without them."""
    if not articles:
        return []
    try:
        return await get_vectors([article['full_text'] for article in articles])
    except Exception as e:
        raise errors.analysis_failed(e) from e


@observability.traced("check_cache_or_build", inputs=lambda a: {"key": a["key"], "from": a["window"]["from"]}, outputs=_summary)
async def _load_or_build_since(key: str, search_query: str, window: dict):
    start_time = time.time()
    label = _window_label(key, window)

    cached = await cache_service.get_since_articles(key, window["from_hour"], window.get("to_hour"))
    observability.annotate(path="cache_hit" if cached is not None else "cache_miss_build")
    if cached is not None:
        data = await _since_from_cache(cached)
        print(f"[INFO] Check cache HIT for {label}: {len(data['articles'])} articles in {time.time() - start_time:.2f}s")
        return data
    print(f"[INFO] Check cache MISS for {label}. Fetching.")

    await limits.check_build(f"the check for {label}")
    async with _build_slot(f"Check for {label}"):
        data = await _build_since(key, search_query, window)
    print(f"[INFO] Check build for {label} finished in {time.time() - start_time:.2f}s: "
          f"{data['articles_found']} found, {len(data['articles'])} readable, {len(data['unreadable'])} unreadable")
    return data


@observability.traced("check_from_cache", inputs=lambda a: {"articles": len(a["cached"].get("articles", []))}, outputs=_summary)
async def _since_from_cache(cached):
    """Hit path: the cached article list -> page texts (scraping any that expired) -> article vectors."""
    articles = cached.get("articles", [])
    with_text = await _attach_pages(articles) if articles else []
    readable = {article['url'] for article in with_text}
    lost = [_pick(article, UNREADABLE_FIELDS) for article in articles if article['url'] not in readable]
    if lost:
        print(f"[WARN] {len(lost)} cached check article(s) couldn't be read again.")
    return {
        "articles": with_text,
        "article_vectors": await _article_vectors(with_text),
        "unreadable": cached.get("unreadable", []) + lost,
        "articles_found": cached.get("articles_found", len(articles)),
        "built_at": cached.get("built_at"),
        "window": cached.get("window", {}),
        **({"total_articles": cached["total_articles"]} if cached.get("total_articles") is not None else {}),
    }


@observability.traced("check_build", inputs=lambda a: {"key": a["key"], "from": a["window"]["from"]}, outputs=_summary)
async def _build_since(key: str, search_query: str, window: dict):
    """
    Miss path of a check: GNews from window['from'] -> page texts -> article vectors -> group
    -> rank + choose. Returns
      articles         readable articles with full_text, theme_id, unique, indexed, similarity
      article_vectors  one vector per article, same order
      unreadable       articles found but not readable (url, title, source_name, published_at)
      articles_found   how many GNews returned
      built_at, window ({from, from_hour, to_approx}; gap_not_covered is added per request)
      total_articles   how many GNews has for the window, when it says so (feature 6 H; not for a catch-up)
    A catch-up's window (news_fetcher.past_window) is several searches, joined: see _search.
    No articles in the window, or none readable, is a result (the check shows "nothing new" or
    the unreadable ones), not an error. Raises AppError if GNews or Gemini fails.
    Cached like a report build: only if it fully succeeded, and not when nothing was readable
    (a blocked page may be readable on the next try).
    """
    built_at = build_time()
    found, total = await _search(search_query, window)
    # Blocked sites and purged URLs aren't counted or listed, not even as unreadable (feature 3 #54, #55)
    found, _ = await _screen(found)
    result = {
        "articles": [], "article_vectors": [], "unreadable": [],
        "articles_found": len(found), "built_at": built_at,
        "window": {k: window[k] for k in ("from", "from_hour", "to_approx")},
        **({"total_articles": total} if total is not None else {}),
    }

    def cache_entry():
        return {**{k: v for k, v in result.items() if k != "article_vectors"},
                "articles": [_pick(article, ARTICLE_META_FIELDS) for article in result["articles"]]}

    if not found:
        print(f"[INFO] No articles for {_window_label(key, window)}.")
        await cache_service.set_since_articles(key, window["from_hour"], cache_entry(), window.get("to_hour"))
        return result

    # One search's worth of pages at a time: two at once would double the memory the page caps allow for
    articles = []
    for i in range(0, len(found), GNEWS_MAX_ARTICLES):
        articles += await _attach_pages(found[i:i + GNEWS_MAX_ARTICLES])
    readable = {article['url'] for article in articles}
    result["unreadable"] = [_pick(article, UNREADABLE_FIELDS) for article in found if article['url'] not in readable]
    if not articles:
        print(f"[WARN] Check for '{key}': {len(found)} found, none readable. Not cached.")
        return result

    vectors = await _article_vectors(articles)
    clustering_ok, ranking_ok, _ = await _group_and_choose(key, _window_label(key, window), articles, vectors)
    result.update(articles=articles, article_vectors=vectors)

    if clustering_ok and ranking_ok:
        await cache_service.set_since_articles(key, window["from_hour"], cache_entry(), window.get("to_hour"))
    else:
        print(f"[WARN] Check build for '{key}' not cached (clustering ok: {clustering_ok}, ranking ok: {ranking_ok}).")
    return result
