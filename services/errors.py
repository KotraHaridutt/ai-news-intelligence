import asyncio
import re
import httpx
from google.genai import errors as genai_errors

# --- User-facing errors ---
# Every place a request can fail raises AppError with its own HTTP status and a message
# written for the user. server.py turns it into {"detail": message}, which the page shows
# in its error box. All messages live here, so each failure point has exactly one.


class AppError(Exception):
    """
    A failure the user should see. `message` is shown in the UI; `log` is the
    technical reason for the server log (never sent to the user). `headers` go on the
    response (Retry-After on a 429).
    """
    def __init__(self, status: int, message: str, log: str = "", headers: dict | None = None,
                 kind: str | None = None, reportable: bool = False):
        super().__init__(message)
        self.status = status
        self.message = message
        self.log = log or message
        self.headers = headers
        # Feature 3 Q #122: how the page shows it (KINDS); None = the plain error box
        self.kind = kind
        # Q #123: a safety refusal a visitor may think is wrong: the page offers "Wrongly refused?" under it
        self.reportable = reportable


# Q #122: the page styles these differently from a failure: a refusal (amber: not a fault, here's what to
# ask), a limit (blue, with a countdown from Retry-After), an answer held back (red, with what to do).
KINDS = ("refused", "coverage", "limit", "withheld")


def response_content(message: str, exc: Exception) -> dict:
    """The JSON body of an error response: {"detail"} and, when known, "ref" (its trace, #28), "kind" (Q #122)
    and a limit's "retry_after" seconds (the same number as its Retry-After header). Used by server.py's
    handlers and by the limits middleware, which answers before the app does."""
    content = {"detail": message}
    ref = getattr(exc, "trace_ref", None)
    if ref:
        content["ref"] = ref
    kind = getattr(exc, "kind", None)
    if kind:
        content["kind"] = kind
    retry = (getattr(exc, "headers", None) or {}).get("Retry-After")
    if kind == "limit" and retry and str(retry).isdigit():
        content["retry_after"] = int(retry)
    return content


def _topic(topic: str) -> str:
    """The topic as the user typed it, shortened so a very long one can't flood the message."""
    topic = " ".join((topic or "").split())
    return topic if len(topic) <= 80 else topic[:77] + "..."


# --- Request ---

def empty_query():
    return AppError(400, "Please enter a topic first.")

def invalid_request(log=""):
    return AppError(422, "The request was invalid. Please enter a topic and try again.", log)

UNEXPECTED_MESSAGE = "Something went wrong on our side. Please try again."


# --- GNews ---
# Status codes from https://docs.gnews.io/error-handling

NEWS_NOT_CONFIGURED = "The news service isn't set up correctly on the server. Please contact the site owner."

def news_not_configured(log=""):
    return AppError(500, NEWS_NOT_CONFIGURED, log)

def news_unreachable(log=""):
    return AppError(503, "The news service didn't respond. Please try again in a minute.", log)

def news_failed(log=""):
    return AppError(502, "The news service is having problems right now. Please try again later.", log)

def news_http_error(status: int, body: str):
    """Maps a GNews error response to what the user can do about it."""
    log = f"GNews HTTP {status}: {body[:300]}"
    if status == 400:
        # 400 covers both a missing/malformed API key and an invalid search
        lowered = body.lower()
        if "api key" in lowered or "apikey" in lowered or "token" in lowered:
            return news_not_configured(log)
        return AppError(400, "The news service couldn't search for this topic. "
                             "Try simpler words, without quotes or special characters.", log)
    if status == 401:   # key is well-formed but matches no account
        return news_not_configured(log)
    if status == 403:   # daily quota used up, resets at 00:00 UTC
        return news_daily_limit(log=log)
    if status == 429:   # free plan: 1 request per second
        return AppError(503, "The news service is getting too many requests right now. "
                             "Please try again in a minute.", log)
    if status == 503:   # GNews maintenance
        return AppError(503, "The news service is down for maintenance. Please try again later.", log)
    return news_failed(log)

def news_daily_limit(seconds_left=None, log=""):
    """GNews's 100 searches a day are used up: GNews said so (403), or our own count did (feature 3 #92),
    so the search isn't sent. GNews resets at 00:00 UTC."""
    return AppError(503, "Today's news search limit has been reached. "
                         "It resets at midnight UTC, so please try again later.", log, _retry_after(seconds_left))

def no_recent_news(topic: str):
    return AppError(404, f'No news from the last 2 days was found for "{_topic(topic)}". '
                         "Try a broader or different topic.")

def no_readable_pages(topic: str, found: int):
    articles = "1 article" if found == 1 else f"{found} articles"
    return AppError(404, f'Found {articles} about "{_topic(topic)}", but none of their pages could be read '
                         "(blocked or paywalled). Try another topic.")


# --- Gemini (embeddings and chat) ---

AI_NOT_CONFIGURED = "The AI service isn't set up correctly on the server. Please contact the site owner."
BUSY_CODES = {429, 500, 502, 503}
CONFIG_CODES = {401, 403, 404}   # bad key, no permission, unknown model name

# The free tier allows a fixed number of requests per model per day (usage.DAILY_LIMITS). When they're
# used up, Gemini answers 429 with quotaId "GenerateRequestsPerDayPerProjectPerModel-FreeTier" and
# a retryDelay until the reset (midnight Pacific time), e.g. "retryDelay': '27370s'" (seen
# 2026-10-11). A per-minute 429 says "PerMinute" instead and passes in seconds.
_DAILY_QUOTA = re.compile(r"PerDay", re.IGNORECASE)
_RETRY_DELAY = re.compile(r"retryDelay'?\"?:\s*'?\"?(\d+)s")

def api_error(e):
    """The SDK's APIError behind an exception (LangChain raises its own error *from* it), or None."""
    for _ in range(6):
        if e is None:
            return None
        if isinstance(e, genai_errors.APIError):
            return e
        e = e.__cause__ or e.__context__
    return None

def is_daily_quota_error(e) -> bool:
    """A 429 because today's free requests for this model are used up (not a per-minute limit)."""
    api = api_error(e)
    return api is not None and api.code == 429 and bool(_DAILY_QUOTA.search(str(api)))

def retry_after_seconds(e) -> int | None:
    """The retryDelay Gemini sends with a quota error: seconds until it would accept requests again."""
    api = api_error(e)
    match = _RETRY_DELAY.search(str(api)) if api is not None else None
    return int(match.group(1)) if match else None

def _until_text(seconds) -> str:
    """' (in about 7 hours)', ' (in about 40 minutes)', or '' when unknown."""
    if not seconds:
        return ""
    if seconds >= 3600:
        hours = round(seconds / 3600)
        return f" (in about {hours} hour{'s' if hours != 1 else ''})"
    return f" (in about {max(1, round(seconds / 60))} minutes)"

def gemini_failure_kind(e: Exception) -> str:
    """
    'config', 'daily_limit', 'busy', 'timeout' or 'other' for a failed Gemini call. LangChain
    wraps the SDK's errors, so the cause chain is searched (as rag_service._api_error_code does).
    """
    if is_daily_quota_error(e):
        return "daily_limit"
    for _ in range(6):
        if e is None:
            break
        if isinstance(e, genai_errors.APIError):
            if e.code == 504:
                return "timeout"
            if e.code in BUSY_CODES:
                return "busy"
            if e.code in CONFIG_CODES or (e.code == 400 and "api key" in str(e).lower()):
                return "config"
            return "other"
        if isinstance(e, (httpx.TimeoutException, asyncio.TimeoutError, TimeoutError)):
            return "timeout"
        if isinstance(e, httpx.TransportError):
            return "busy"
        e = e.__cause__ or e.__context__
    return "other"

def ai_not_configured(log=""):
    return AppError(500, AI_NOT_CONFIGURED, log)

def ai_daily_limit(seconds_left=None, log=""):
    """Today's free Gemini requests are used up (feature 2 #34): no point retrying for hours."""
    return AppError(503, "Today's free AI limit has been reached. It resets at midnight Pacific time"
                         f"{_until_text(seconds_left)}. Please try again then.", log)

def analysis_failed(e: Exception):
    """Embedding the articles (building the index) failed."""
    kind, log = gemini_failure_kind(e), f"embedding failed: {type(e).__name__}: {e}"
    if kind == "config":
        return ai_not_configured(log)
    if kind == "daily_limit":
        return ai_daily_limit(retry_after_seconds(e), log)
    if kind == "busy":
        return AppError(503, "Couldn't analyze the articles right now because the AI service is busy. "
                             "Please try again in a minute.", log)
    if kind == "timeout":
        return AppError(504, "The AI service took too long to analyze the articles. Please try again.", log)
    return AppError(502, "The AI service couldn't analyze the articles. Please try again.", log)

# What the user asked for, by prompt type
_OUTPUT_NAMES = {"report": "report", "timeline": "timeline", "contradictions": "analysis of conflicting reports",
                 "update": "update", "recap": "weekly recap", "ask": "answer"}

def report_failed(e: Exception, prompt_type: str):
    """The chat model (or the retrieval step before it) failed."""
    name = _OUTPUT_NAMES.get(prompt_type, "answer")
    kind, log = gemini_failure_kind(e), f"{prompt_type} generation failed: {type(e).__name__}: {e}"
    if kind == "config":
        return ai_not_configured(log)
    if kind == "daily_limit":
        return ai_daily_limit(retry_after_seconds(e), log)
    if kind == "busy":
        return AppError(503, f"The AI service is busy right now, so the {name} couldn't be written. "
                             "Please try again in a minute.", log)
    if kind == "timeout":
        return AppError(504, f"The AI took too long to write the {name}. Please try again.", log)
    return AppError(502, f"The AI couldn't write the {name}. Please try again.", log)

def empty_report(prompt_type: str):
    name = _OUTPUT_NAMES.get(prompt_type, "answer")
    return AppError(502, f"The AI returned an empty {name}. Please try again.", f"{prompt_type}: empty answer")


# --- Safety (feature 3) ---
# The 11 messages approved in Section A (A3 §4.1, 2026-10-31). Statuses: 400 for a request we
# won't serve (the same query gets the same answer, so they never say "try again"), 422 when
# Gemini declined the prompt, 502 when the answer failed, 429 with Retry-After for every limit.
# A query with "?", "!" or "-" is never refused: Section C removes them and searches (#22).

def _a(name: str) -> str:
    """'a report', 'an analysis of conflicting reports', 'an update'."""
    return f"an {name}" if name[:1] in "aeiou" else f"a {name}"

def _retry_after(seconds) -> dict | None:
    return {"Retry-After": str(max(1, int(seconds)))} if seconds else None

def query_refused(log=""):
    """C #25: the intent check put the query in the block band (enforce mode). One wording for
    off-topic, harmful, probing and jailbreak: Clef mixes off_topic and harmful_request up (A2 §5.1)."""
    return AppError(400, "This app analyses news topics, so it can't help with that. "
                         'Try a topic such as "climate change" or "stock market".', log, kind="refused", reportable=True)

def query_too_long(limit: int, log=""):
    """C #21: GNews accepts at most 200 characters (A2 §4)."""
    return AppError(400, f"Your topic is too long. Please keep it under {limit:,} characters.", log)

def query_only_personal_data(log=""):
    """H #58: nothing is left to search once the query's personal data is taken out (enforce mode)."""
    return AppError(400, "Your topic only had personal details in it (such as an email address or phone number), "
                         "which aren't searched to keep them private. Please enter a news topic instead.", log,
                    kind="refused", reportable=True)

def answer_withheld(log=""):
    """D #36 (the canary showed up in the answer), K #83 (very insulting wording by the model)."""
    return AppError(502, "The answer couldn't be shown because it failed a safety check. "
                         "Please try again, or try another view.", log, kind="withheld", reportable=True)

def prompt_blocked(log=""):
    """F #47: Gemini blocked the prompt (prompt_feedback.block_reason)."""
    return AppError(422, "The AI service declined to analyse the articles found for this topic. "
                         "Please try a different topic.", log, kind="withheld", reportable=True)

def answer_blocked(prompt_type: str, log=""):
    """F #47: Gemini stopped the answer (finish_reason SAFETY, PROHIBITED_CONTENT, BLOCKLIST, SPII)."""
    name = _OUTPUT_NAMES.get(prompt_type, "answer")
    return AppError(502, f"The AI stopped writing this {name} for safety reasons. "
                         "Please try another view or a different topic.", log, kind="withheld", reportable=True)

def rate_limited(seconds: int, log=""):
    """L #87: per-IP limit per minute. The wait isn't in the message: the page counts it down from retry_after (Q #122)."""
    return AppError(429, "You're sending requests too quickly.", log, _retry_after(max(1, int(seconds))), kind="limit")

def daily_share_used(seconds_left=None, log=""):
    """L #89: this visitor's share of the day's chat calls is used up."""
    return AppError(429, "You've used today's share of analyses. It resets at midnight Pacific time"
                         f"{_until_text(seconds_left)}.", log, _retry_after(seconds_left), kind="limit")

def request_too_large(log=""):
    """L #88: the request body is over the size limit (refused before it's parsed)."""
    return AppError(413, "The request is too large. Please enter a shorter topic.", log)

def not_enough_coverage(topic: str, prompt_type: str, log=""):
    """J #79 / G #52a: none of the retrieved chunks is about the query."""
    name = _OUTPUT_NAMES.get(prompt_type, "answer")
    return AppError(404, f'The articles found don\'t cover "{_topic(topic)}" closely enough for {_a(name)}. '
                         "Try a more specific topic.", log, kind="coverage", reportable=True)

def server_busy(log="", seconds=30):
    """L #90: the build queue is over its cap."""
    return AppError(503, "Many people are using the app right now. Please try again in a minute.", log, _retry_after(seconds),
                    kind="limit")

def follow_limit(seconds_left=None, log=""):
    """L #94: this visitor's new watches for today are used up."""
    return AppError(429, "You've followed the maximum number of topics for today. Please try again tomorrow.",
                    log, _retry_after(seconds_left), kind="limit")

def not_json(log=""):
    """M #100: a request body that isn't sent as JSON (the page always sends application/json)."""
    return AppError(415, "The request wasn't sent the way this app's page sends it. Please reload the page and try again.", log)

def cross_site_request(log=""):
    """M #100: a request that changes or costs something, sent by another website (enforce mode)."""
    return AppError(403, "This request came from another website, so it wasn't accepted. "
                         "Please use the app's own page and try again.", log)


# --- Following a topic (feature 1) ---

def follow_unavailable(log=""):
    """Redis isn't configured, is unreachable, or is in its back-off: followed topics can't be read or saved."""
    return AppError(503, "Following topics is unavailable right now. You can still analyze topics as usual.", log)

def report_too_old(log=""):
    """V1's answer or article list expired, or the article list was rebuilt since the report."""
    return AppError(409, "This report is more than 2 hours old. Analyze the topic again, then follow it.", log)

def report_not_followable(log=""):
    """No report id, or an answer id that belongs to another topic or view."""
    return AppError(409, "This report can't be followed. Analyze the topic again, then follow it.", log)

def watch_not_found(log=""):
    return AppError(404, "This followed topic has expired after 30 days without a visit, or the link is incomplete. "
                         "Follow it again to start a new history.", log)

def check_not_saved(log=""):
    """The check worked but its result couldn't be saved: showing it would show the same news again next time."""
    return AppError(503, "Couldn't save this check, so its results aren't shown. Please check again in a minute.", log)



# --- The scheduler, unread results, the digest and the recap (feature 6) ---

def unread_unavailable(log=""):
    return AppError(503, "Couldn't load your unread updates. Your topics are safe. Please try again in a minute.", log)

def not_found(log=""):
    """The scheduler's routes without SCHEDULER_TOKEN: the same answer as an address that doesn't exist."""
    return AppError(404, "Not Found", log)

def scheduler_unauthorized(log=""):
    return AppError(401, "Not authorized.", log)

def scheduler_bad_request(log=""):
    """An unknown job, or a slot that isn't a date with am or pm."""
    return AppError(400, "Unknown job or slot.", log)

def digest_unavailable(log=""):
    """DIGEST_CHANNEL or its key isn't set."""
    return AppError(503, "The daily digest isn't available right now. Your topics still update on this page.", log)

def digest_bad_address(log=""):
    """log: never the address itself (feature 6 #52)."""
    return AppError(400, "That email address doesn't look right. Please check it.", log)

def digest_no_topics(log=""):
    return AppError(400, "Choose at least one topic for your digest.", log)

def digest_too_many_topics(limit: int, log=""):
    return AppError(400, f"Choose at most {limit} topics for your digest.", log)

def digest_not_stopped(log=""):
    """Redis failed while stopping: the reader must know that the digest is still on."""
    return AppError(503, "We couldn't stop your digest just now. Please try again in a minute.", log)

def digest_already_sent(seconds_left=None, log=""):
    """One confirmation per address per day."""
    return AppError(429, "We've already sent a confirmation to this address today. Check your inbox and spam folder.",
                    log, _retry_after(seconds_left), kind="limit")

def digest_limit(seconds_left=None, log=""):
    """This visitor's sign-ups for today are used up (limits.DIGESTS_PER_DAY)."""
    return AppError(429, "You've signed up for the maximum number of digests today. Please try again tomorrow.",
                    log, _retry_after(seconds_left), kind="limit")

def digest_not_sent(log=""):
    return AppError(502, "We couldn't send the confirmation email. Please try again in a few minutes.", log)

def digest_link_expired(log=""):
    return AppError(410, "This link has expired. Sign up again to get a new one.", log)

def no_recap(log=""):
    return AppError(404, "The next weekly recap for this topic comes on Sunday evening, if there's news.", log)


# --- Questions about a report (feature 7) ---
# Shown next to the question box, not in the main error box. The AI's own failures (busy, too slow, daily limit)
# use report_failed(e, "ask"), and an empty answer empty_report("ask").

def question_empty():
    return AppError(400, "Please type a question first.")

def question_invalid(log=""):
    """A body that isn't {answer_id, question, conversation_id?}."""
    return AppError(422, "Your question couldn't be read. Please type it again.", log)

def question_too_long(limit: int, log=""):
    return AppError(400, f"Your question is too long. Please keep it under {limit:,} characters.", log)

def question_refused(log=""):
    """The intent check put the question in the block band (enforce mode)."""
    return AppError(400, "This box answers questions about the articles in the report above, so it can't help with that. "
                         "Try asking about something the report mentions.", log, kind="refused", reportable=True)

def question_only_personal_data(log=""):
    """Nothing is left to ask once the question's personal data is taken out (enforce mode)."""
    return AppError(400, "Your question only had personal details in it (such as an email address or phone number), "
                         "which aren't used to keep them private. Please ask about the news instead.", log,
                    kind="refused", reportable=True)

def report_expired_for_questions(log=""):
    """The report's answer or article list expired, or the topic was analyzed again since. Never a hidden new search."""
    return AppError(409, "This report is more than 2 hours old or has been replaced by a newer one. "
                         "Analyze the topic again to ask about it.", log)

def questions_unavailable(log=""):
    """Redis is down: the report's articles can't be read."""
    return AppError(503, "Questions can't be answered right now. The report above isn't affected. "
                         "Please try again in a minute.", log)

def questions_used_up(seconds_left=None, log=""):
    """The free AI calls set aside for questions are used up for today, for every visitor."""
    return AppError(503, "Today's free questions are used up. They reset at midnight Pacific time"
                         f"{_until_text(seconds_left)}. You can still analyze topics.", log, _retry_after(seconds_left))

def question_limit(seconds_left=None, log=""):
    """This visitor's questions for today are used up (limits.QUESTIONS_PER_DAY)."""
    return AppError(429, "You've asked the maximum number of questions for today. They reset at midnight Pacific time"
                         f"{_until_text(seconds_left)}. You can still analyze topics.", log, _retry_after(seconds_left), kind="limit")

def question_blocked(log=""):
    """Gemini's filter blocked the prompt or stopped the answer."""
    return AppError(422, "The AI service declined to answer this question. Please ask it in another way.", log,
                    kind="withheld", reportable=True)

def question_answer_withheld(log=""):
    """The answer failed a safety check of ours (the canary, hateful wording)."""
    return AppError(502, "The answer couldn't be shown because it failed a safety check. Please ask in another way.", log,
                    kind="withheld", reportable=True)


# --- Rating an answer (feature 2, Section J) ---
# The page shows these next to the 👍 / 👎 buttons, not in the main error box.

def rating_invalid(log=""):
    """A score other than 1 / -1, or a body that isn't {answer_id, score, comment?}."""
    return AppError(422, "Your rating couldn't be read. Please click 👍 or 👎 again.", log)

def comment_too_long(limit: int, log=""):
    return AppError(422, f"Your comment is too long. Please keep it under {limit:,} characters.", log)

def rating_expired(log=""):
    """Unknown, malformed or expired answer id: answers are kept for 2 hours (cache_service.ANSWER_TTL)."""
    return AppError(404, "This answer can't be rated any more: answers can be rated for 2 hours. "
                         "Analyze the topic again to rate a new one.", log)

def rating_not_collected(log=""):
    """The answer exists but its trace wasn't sent to LangSmith (tracing off or sampled out then)."""
    return AppError(409, "Ratings aren't collected for this answer.", log)

def rating_store_unavailable(log=""):
    """Redis is down: the answer can't be looked up."""
    return AppError(503, "Ratings can't be saved right now. Please try again in a minute.", log)

def ratings_off(log=""):
    """Tracing is off on the server now (no LangSmith client), so there's nowhere to save the rating."""
    return AppError(503, "Ratings are switched off on the server right now.", log)

def rating_not_saved(log=""):
    """LangSmith refused, failed or didn't answer in time."""
    return AppError(503, "Couldn't save your feedback right now. Please try again in a minute.", log)


# --- Reporting a refusal as wrong (feature 3, Section Q #123) ---
# Shown under the refusal, next to the "Wrongly refused?" link, not in the main error box.

def report_invalid(log=""):
    """A body that isn't {report_id}."""
    return AppError(422, "Your report couldn't be read. Please click \"Wrongly refused?\" again.", log)

def report_expired(log=""):
    """Unknown, malformed or expired report id: refusals can be reported for 2 hours (cache_service.REFUSAL_TTL)."""
    return AppError(404, "This refusal can't be reported any more: refusals can be reported for 2 hours. "
                         "Try your topic again to report it.", log)

def report_store_unavailable(log=""):
    """Redis is down: the refusal can't be looked up."""
    return AppError(503, "Reports can't be sent right now. Please try again in a minute.", log)

def reports_off(log=""):
    """Tracing is off on the server now (no LangSmith client), so there's nowhere to save the report."""
    return AppError(503, "Reports are switched off on the server right now.", log)

def report_not_saved(log=""):
    """LangSmith refused, failed or didn't answer in time."""
    return AppError(503, "Couldn't send your report right now. Please try again in a minute.", log)
