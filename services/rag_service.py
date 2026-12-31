import os
import re
import json
import asyncio
import random
from datetime import date, datetime, timezone
import numpy as np
from dotenv import load_dotenv

# observability sets up tracing (one client, redaction) for every model call made from here,
# also when a script imports this module without server.py
from services import cache_service, errors, model_versions, observability, online_checks, prompts, rerank_service, usage  # noqa: F401
from services.news_fetcher import has_enough_text
from services.safety import articles as safety_articles, canary, faithfulness, gemini, privacy, provenance, relevance
from services.safety.text import strip_invisible

# --- LangChain Imports ---
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings  # noqa: F401 (old probes use rag.ChatGoogleGenerativeAI)
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

load_dotenv()
if not os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
    print("[ERROR] GEMINI_API_KEY/GOOGLE_API_KEY not found. Please set it in your .env file.")

EMBEDDING_MODEL = "gemini-embedding-001"
# LangChain embeds documents as RETRIEVAL_DOCUMENT and queries as RETRIEVAL_QUERY,
# which give different vectors for the same text, so the task type is part of the cache key.
DOCUMENT_TASK_TYPE = "RETRIEVAL_DOCUMENT"
EMB_CACHE_MODEL = f"{EMBEDDING_MODEL}:{DOCUMENT_TASK_TYPE}"
# The query is embedded as RETRIEVAL_QUERY (the side of the pair that is compared against documents)
QUERY_TASK_TYPE = "RETRIEVAL_QUERY"
EMB_QUERY_CACHE_MODEL = f"{EMBEDDING_MODEL}:{QUERY_TASK_TYPE}"

# Chat model for the report / timeline / contradictions answers.
# gemini-3.6-flash first, gemini-3.5-flash-lite when it's overloaded or too slow (feature 6 K, 2026-12-31).
# Until then the other model was gemini-3.8-flash: in 13 days on prod it didn't answer once (503 "high
# demand" or no answer in time), so there was no fallback in practice. The newer free ones, Gemini 4 Hydrogen
# and Helium, answered 0 of 20 test calls. Flash-Lite answered all of its calls, in 4-16 s; its reports are as
# good, its contradictions thinner, so it comes second (.local/tests/compare_fallback_models.py).
# - No temperature: Google recommends the default (1.0) for Gemini 3+ models; lower values
#   can cause looping. LangChain sends no temperature for Gemini 3+ when it isn't set.
# - thinking_level="low": the task is writing from the retrieved context, not multi-step
#   reasoning, and the default ("high") adds reasoning tokens and latency. Flash-Lite needs "medium"
#   (MODEL_SETTINGS).
# - Timeout + fallback: a new model can be overloaded (measured: 503 "high demand", one call
#   took 89 s, another 190 s). Each attempt is cut off after CHAT_TIMEOUT_SECONDS. A busy answer
#   (408, 429, 5xx) is retried (CHAT_ATTEMPTS attempts per model); a timed-out attempt is not:
#   another 40 s on the same slow model would use up the fallback's time, so it goes straight
#   to the fallback, a stable older Flash model. (Before feature 2 the Google SDK did the
#   retries, and the comment here said timeouts were retried; they never were: the SDK's async
#   path uses aiohttp and its retry rule only knows httpx timeouts. Feature 2, Section A1.)
# - The retries are LangChain's with_retry, not the SDK's: each attempt is then its own traced
#   run (tag retry:attempt:2), so a retried 429 shows up, and is counted, instead of looking
#   like one slow call. The SDK is set to 1 attempt, its "no retries" value.
# GEMINI_CHAT_MODEL / GEMINI_FALLBACK_MODEL override the models without a code change
# (thinking_level needs Gemini 3+).
CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.6-flash")
FALLBACK_CHAT_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
THINKING_LEVEL = "low"
# What a model needs instead of the settings above. Flash-Lite at "low" copied the timeline's format brackets,
# misspelled an outlet, put an event on the wrong day and reported 3 of 5 told stories as new; at "medium" it did
# none of that. Thinking counts toward the output cap (a timeline used 3,506 tokens and was cut at its 3,072),
# so its caps get this much more room.
MODEL_SETTINGS = {"gemini-3.5-flash-lite": {"thinking_level": "medium", "extra_output_tokens": 4096}}

def model_setting(model_name, name, default):
    return MODEL_SETTINGS.get(model_name.removeprefix("models/"), {}).get(name, default)

CHAT_TIMEOUT_SECONDS = 40     # per attempt (prod, 13 days to 2026-12-30: the 10 answers that arrived took 29 s or less)
CHAT_ATTEMPTS = 2             # per model, including the first try
# Deadline for the whole answer step (retrieval + every attempt on both models). Without it a slow
# primary and a slow fallback could together outlast the page's 150 s (static/app.js), and the user
# would see "took too long" from the page instead of the real reason. Room for one full attempt on
# each model: with 45 s + 75 s, a primary that hung left the fallback about 29 s, and prod cut it off
# 8 times in 13 days. A fast failure such as a 429 still falls back within seconds.
CHAT_DEADLINE_SECONDS = 95
DEADLINE_CANCELLED = "cancelled: the answer step's deadline passed while this attempt was still running"

# Output cap per view (feature 3 #66): Gemini's max_output_tokens. Thinking counts toward it, and
# 3.6-flash thinks up to 1,352 tokens even at thinking_level="low", so the caps are about 2x
# the largest total output measured (2,158 tokens, A2 §3), far above any visible answer (~900 tokens).
# An answer that reaches its cap ends with finish_reason MAX_TOKENS: it's shown with a note and
# flagged (safety/output.py). The fact check's cap is FACT_CHECK_MAX_OUTPUT_TOKENS. A model with
# extra_output_tokens (MODEL_SETTINGS) adds them to every cap it's given.
MAX_OUTPUT_TOKENS = {"report": 4608, "contradictions": 4608, "timeline": 3072}
FACT_CHECK_MAX_OUTPUT_TOKENS = 3072

# --- Retrieval (gap_4 Section D) ---
# Measured on 8 topics: indexes hold 7-60 chunks, and with k=15 a third of them were sent whole.
# A lower k alone let one long article fill every slot (20 of 60 chunks were one article), so
# each story gets at most STORY_CAP chunks (soft: see _cap_per_story). The log line after each
# answer shows k against the index size ("10 of 22 chunks (k=10, max 3 per story)").
RETRIEVAL_K = 10
STORY_CAP = 3

# Feature 5 (E1): a view can get another k than RETRIEVAL_K. Off by default ({}: every view gets 10).
# Measured on the 6 eval topics (feature 5 B §3.3): at k=15 the timeline's dated chunks rise from 0.565 to
# 0.704 of the dated must-haves, while a bigger k for every view fails the keep rule (precision, and one
# topic's ndcg). The timeline is the view that lists dated events, so only it is tried with more.
# RETRIEVAL_TIMELINE_K=15 in the environment turns it on; whether it's kept is decided in feature 5 E.
RETRIEVAL_K_BOUNDS = (5, 20)

def _view_k_from_env(env) -> dict:
    """{"timeline": k} from RETRIEVAL_TIMELINE_K, or {} when unset or not a whole number in RETRIEVAL_K_BOUNDS
    (said in the log, and the view keeps RETRIEVAL_K: a typo must not change what the answers read)."""
    raw = (env.get("RETRIEVAL_TIMELINE_K") or "").strip()
    if not raw:
        return {}
    low, high = RETRIEVAL_K_BOUNDS
    try:
        k = int(raw)
    except ValueError:
        k = None
    if k is None or not low <= k <= high:
        print(f"[WARN] RETRIEVAL_TIMELINE_K={raw!r} ignored: a whole number from {low} to {high} is expected; "
              f"the timeline keeps k={RETRIEVAL_K}")
        return {}
    return {"timeline": k}

RETRIEVAL_K_BY_VIEW = _view_k_from_env(os.environ)

def retrieval_k(view: str) -> int:
    """How many chunks this view's answer gets: its own k if one is set, else RETRIEVAL_K."""
    return RETRIEVAL_K_BY_VIEW.get(view, RETRIEVAL_K)

# How each prompt type picks its chunks. All three show the model the user's own query.
# "rerank" (feature 4, Section D), used only while RERANK_MODE=on: how the reranker's scores reorder the
# search's ranking of the whole index, before the per-story cap:
#   "order"   the reranker's order (ties keep the search's order)
#   "fusion"  reciprocal rank fusion of the search's and the reranker's orders (A §3.5: keeps most of
#             the gain on a mixed index without the small loss where the search was already right)
#   "mmr"     MMR with the reranker's score as relevance and the chunk vectors for difference
#   "off"     the search's ranking as it is
# The reranker is asked with the plain query (the same for every view, so the views share one call and
# its cache); "rerank_query": "search" sends the view's search query instead (the timeline's suffix).
# Both can be one value, or one per engine ({"cohere": ..., "cloudflare": ...}): the method is the one of
# the engine that actually ranked (a fallback uses its own), the query that of the engine tried first.
# Chosen in Section E (docs/E-reranker-comparison.md), measured on 15 examples against the search alone:
#   Cohere rerank-v4.0-pro: "order" for report and timeline, "mmr" for contradictions (ndcg@k +0.127,
#     4 topics better, none worse; "order" there scored higher but cut the stories from 5.4 to 4.2)
#   Cloudflare bge-reranker-base: "fusion" everywhere (+0.082, 5 of 5 topics better; plain "order" was
#     +0.055, 2 better and 1 worse), and the timeline's search query (dated chunks +0.066)
RETRIEVAL_SETTINGS = {
    # The chunks closest to the query
    "report": {"search": "similarity", "rerank": {"cohere": "order", "cloudflare": "fusion"}},
    # Searched with date and event words added, so chunks that date events rank higher.
    # Suffix chosen from 5 measured on 3 topics: most date words in the chunks (56 vs 43 for the
    # plain query and 47 for "dates events announced timeline"; .local/tests/timeline_suffix_gap4.py)
    "timeline": {"search": "similarity", "query_suffix": " what happened and when: dates, days, announcements",
                 "rerank": {"cohere": "order", "cloudflare": "fusion"},
                 # Cohere: the plain query shares the topic's one call (the trial's 1,000 a month); the search
                 # query was better still (ndcg@k +0.026, dated chunks +0.047) for a second call per topic
                 "rerank_query": {"cohere": "plain", "cloudflare": "search"}},
    # MMR: each next chunk must also differ from the ones already picked, so repeated wire
    # copy gives way to other viewpoints (lambda_mult 0.5: relevance and difference count equally).
    # Reranked, it stays MMR: the reranker's score replaces the search's as the relevance.
    "contradictions": {"search": "mmr", "lambda_mult": 0.5, "rerank": {"cohere": "mmr", "cloudflare": "fusion"}},
}
RERANK_METHODS = ("order", "fusion", "mmr", "off")
# Reciprocal rank fusion's constant (the usual 60): a chunk's fused score is 1/(60 + rank) summed over
# the two orders, so neither order's top few dominate
RRF_K = 60

# The busy answers worth another attempt: the Google SDK's own list (408 included), except 504.
# The SDK sends our timeout to Google, and Gemini answers 504 DEADLINE_EXCEEDED when it runs out
# (seen 2026-10-19: every attempt "504 after 44 s"). That is a timeout, so it goes straight to the
# fallback like one; retrying it used the rest of the deadline and the fallback never ran.
CHAT_RETRYABLE_CODES = {408, 429, 500, 502, 503}

def _api_error_code(e):
    """The Gemini API status code behind an exception, or None (errors.api_error searches the
    cause chain: LangChain raises its own error *from* the SDK's APIError)."""
    api = errors.api_error(e)
    return api.code if api is not None else None

def _is_chat_retryable(e):
    # A timeout isn't an APIError, so it isn't retried (see above). Neither is a 429 for the
    # daily quota: it can't pass before midnight Pacific, so it goes straight to the fallback.
    return _api_error_code(e) in CHAT_RETRYABLE_CODES and not errors.is_daily_quota_error(e)

def _chat_model(model_name, role="primary", max_output_tokens=None):
    """One chat model without retries (1 = no retries in this SDK; 0 would mean its default).
    The usage callback sees every attempt: tokens, cost, the daily count, one log line (#31).
    Gemini's safety thresholds are set explicitly (feature 3 #45, safety/gemini.py), and a block
    comes back as a blocked reply, not an exception (GeminiChat, #47): raise_if_blocked turns it
    into GeminiBlocked after the fallback wrapper, so a block never reaches the fallback model.
    max_output_tokens: a fixed cap (the fact check's); the views pass theirs per call (with_cap). Either way
    the model adds its own extra_output_tokens (MODEL_SETTINGS)."""
    extra = model_setting(model_name, "extra_output_tokens", 0)
    return gemini.GeminiChat(
        model=model_name,
        thinking_level=model_setting(model_name, "thinking_level", THINKING_LEVEL),
        extra_output_tokens=extra,
        timeout=CHAT_TIMEOUT_SECONDS,
        max_retries=1,
        safety_settings=gemini.SETTINGS,
        callbacks=[usage.UsageHandler(role)],
        **({"max_output_tokens": max_output_tokens + extra} if max_output_tokens else {}),
    )

# After the chat model and its fallback (#47): a blocked reply raises GeminiBlocked here, once
BLOCK_CHECK = RunnableLambda(gemini.raise_if_blocked, name="gemini_block_check")

def _retrying(runnable):
    """CHAT_ATTEMPTS attempts on a busy answer, waiting ~1-2 s, ~2-3 s between them (exponential,
    with jitter: the SDK's old timing). Applied after with_structured_output in the fact check."""
    return runnable.with_retry(retry_if_exception_type=_is_chat_retryable, stop_after_attempt=CHAT_ATTEMPTS,
                               wait_exponential_jitter=True)

# Initialize Models (the one embeddings client used by clustering and indexing)
# The chat models retry through with_retry (see above).
# The embeddings client has no retries, so embedding calls go through call_with_retry below.
try:
    llm = _retrying(_chat_model(CHAT_MODEL)).with_fallbacks([_retrying(_chat_model(FALLBACK_CHAT_MODEL, "fallback"))])
    # Used instead of llm while the primary's daily quota is used up (#34)
    llm_fallback_only = _retrying(_chat_model(FALLBACK_CHAT_MODEL, "fallback"))
    embeddings_model = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    print("[INFO] RAG models loaded successfully.")
except Exception as e:
    print(f"[ERROR] Failed to load RAG models: {e}")
    llm = None
    llm_fallback_only = None
    embeddings_model = None

# The chains built above take a per-call max_output_tokens (bound kwargs reach both models through the
# retry and fallback wrappers). A stand-in that a test or an experiment puts in their place may not, so
# only these get the cap.
_CAPPABLE = {id(model) for model in (llm, llm_fallback_only) if model is not None}

def with_cap(model, view):
    """The chat runnable with the view's output cap (#66), when it's one of the Gemini chains built here."""
    cap = MAX_OUTPUT_TOKENS.get(view)
    return model.bind(max_output_tokens=cap) if cap and id(model) in _CAPPABLE else model


def pick_chat_model(full, fallback_only):
    """
    The chat runnable for this call (#34). While the primary model's daily quota is used up
    (it answered a daily-limit 429 earlier today), the fallback is called directly: no wasted
    request, no wait. While both are used up, the request is refused at once with when the
    limit resets, instead of two failing calls.
    """
    primary_left = usage.exhausted(CHAT_MODEL)
    if primary_left is None:
        return full
    fallback_left = usage.exhausted(FALLBACK_CHAT_MODEL)
    if fallback_left is not None:
        raise errors.ai_daily_limit(min(primary_left, fallback_left), "daily quota used up on both chat models")
    observability.annotate(skipped_model=CHAT_MODEL, skipped_for_s=primary_left)
    observability.add_totals(skipped_model=CHAT_MODEL)
    return fallback_only

# PROMPTS: in services/prompts.py (feature 2 E), each with a version. The views read them from
# ANSWER_PROMPTS at call time, and the version recorded on a trace is that of the prompt used. Each
# has a system part and a user part (feature 3 E); an experiment may put a one-part prompt here.
ANSWER_PROMPTS = {name: prompts.get(name) for name in ("report", "timeline", "contradictions")}

# How each retrieved chunk appears in {context} (see prompts.DOCUMENT)
DOCUMENT_PROMPT = PromptTemplate.from_template(prompts.get("document").template)

# Optimized chunking with better overlap for context preservation.
# Created once so every run splits the same text into the same chunks,
# which keeps the chunk hashes (and their cached vectors) stable.
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=300)

# --- Versions (feature 2, Section E) ---
# Everything besides the prompt and the model that decides an answer: how chunks are cut and
# picked, and how the model is called. Its hash is the config version on every answer's trace, so
# answers (and experiments, Section H) can be grouped by "same settings"; any change is a new one.
ANSWER_CONFIG = {
    "chunk_size": text_splitter._chunk_size, "chunk_overlap": text_splitter._chunk_overlap,
    "retrieval_k": RETRIEVAL_K, "story_cap": STORY_CAP, "retrieval": RETRIEVAL_SETTINGS,
    "thinking_level": THINKING_LEVEL, "timeout_s": CHAT_TIMEOUT_SECONDS, "attempts": CHAT_ATTEMPTS,
    "deadline_s": CHAT_DEADLINE_SECONDS, "gemini_safety": gemini.settings_summary(gemini.SETTINGS),
    "max_output_tokens": MAX_OUTPUT_TOKENS, "model_settings": MODEL_SETTINGS,
    # Feature 4: the reranker's mode, engine and models (the per-view method is in "retrieval")
    "rerank": rerank_service.summary(),
    # Feature 5: only when a view has its own k, so the config version stays the same while it's off
    **({"retrieval_k_by_view": RETRIEVAL_K_BY_VIEW} if RETRIEVAL_K_BY_VIEW else {}),
}
CONFIG_VERSION = prompts.version_of(json.dumps(ANSWER_CONFIG, sort_keys=True))


def as_prompt(name: str, prompt) -> prompts.Prompt:
    """A Prompt from a Prompt, or from one text (an older one-part prompt in an experiment)."""
    return prompt if isinstance(prompt, prompts.Prompt) else prompts.Prompt(name, prompt, source="patched")

def prompt_metadata(name: str, prompt) -> dict:
    """The prompt on a trace: its name, the version of the prompt actually sent, and where it came
    from ("code", "hub:<tag>", or "patched" when something replaced the registry's prompt)."""
    prompt, registered = as_prompt(name, prompt), prompts.get(name)
    same = (prompt.system, prompt.template) == (registered.system, registered.template)
    # The Hub commit it was loaded from (feature 3 N #107), only for a Hub prompt: a moved tag shows up here
    commit = {"prompt_commit": registered.commit} if same and registered.commit else {}
    return {"prompt_name": name, "prompt_version": prompt.version, "prompt_source": registered.source if same else "patched",
            "prompt_parts": 2 if prompt.system else 1, **commit}

def answer_prompt(prompt) -> tuple:
    """
    The answer prompt to run and this request's canary marker (feature 3 #36). With a system part
    it's a chat prompt: the system part goes to Gemini as its system_instruction, the user part as
    the user's message (feature 3 #39). A one-part prompt (older ones, in experiments) is sent as
    before. The marker is None when the prompt has no {canary}.
    """
    prompt = as_prompt("answer", prompt)
    marker = canary.new() if "canary" in prompt.variables else None
    if prompt.system:
        return ChatPromptTemplate.from_messages([("system", prompt.system), ("human", prompt.template)]), marker
    return PromptTemplate(template=prompt.template, input_variables=sorted(prompt.variables)), marker

# Where each chunk's page came from (feature 3 #50-#53), copied from its article (pipeline_service
# attaches them with the page): any sentence of an answer can be traced to the exact page version.
PROVENANCE_FIELDS = ("final_url", "site", "listed_site", "redirected", "fetched_at", "page_hash", "page_date",
                     "date_note", "independent_reports")

def chunk_articles(articles):
    """
    Splits each article with enough text into chunks, tagged with its metadata and
    chunk_index (its position in the article: 0, 1, 2...), so a retrieved chunk can be
    traced back to the part of the article it came from, and to the page version (provenance).
    """
    all_chunks = []
    for article in articles:
        # Characters a reader can't see are removed from the text and the title (feature 3 #31)
        text = strip_invisible(article.get('full_text') or '')
        if not has_enough_text(text):
            continue

        metadata = {
            "source": article.get('url', ''),
            "title": strip_invisible(title) if isinstance(title := article.get('title', 'No Title'), str) else title,
            "source_name": article.get('source_name') or '',   # the outlet; "source" is the URL
            "theme_id": article.get('theme_id', -1),
            "published_at": article.get('published_at', ''),
            **{field: article[field] for field in PROVENANCE_FIELDS if article.get(field) is not None},
        }

        for chunk_index, chunk_text in enumerate(text_splitter.split_text(text)):
            # A copy per chunk: the chunks of one article must not share one metadata dict
            all_chunks.append(Document(page_content=chunk_text, metadata={**metadata, "chunk_index": chunk_index}))
    return all_chunks

# --- Retry for Gemini embedding calls ---
RETRY_ATTEMPTS = 3            # retries after the first call
RETRY_BASE_DELAY = 2.0        # seconds: ~2, 4, 8 between attempts, plus up to 1 s jitter
RETRYABLE_CODES = {429, 500, 502, 503, 504}

def _is_retryable(e):
    # A daily-quota 429 can't pass before midnight Pacific: not retried
    return _api_error_code(e) in RETRYABLE_CODES and not errors.is_daily_quota_error(e)

def _embedding_inputs(args, kwargs):
    """What an embedding attempt records: how many texts and characters, or the query itself."""
    first = args[0] if args else None
    if isinstance(first, str):
        inputs = {"text": first}
    else:
        inputs = {"texts": len(first or []), "characters": sum(len(t) for t in first or [])}
    if kwargs.get("task_type"):
        inputs["task_type"] = kwargs["task_type"]
    return inputs

async def call_with_retry(label, fn, *args, **kwargs):
    """
    Awaits fn(*args, **kwargs), retrying rate-limit (429) and server (5xx) errors
    with exponential backoff and jitter. Other errors are raised immediately.
    Each attempt is its own traced run (#21): a retried call shows every try, its error and
    the wait before it, instead of one slow call.
    """
    first = args[0] if args else None
    texts = [first] if isinstance(first, str) else list(first or [])
    characters = sum(len(t) for t in texts)
    waited = 0.0
    for attempt in range(RETRY_ATTEMPTS + 1):
        try:
            tags = [f"retry:attempt:{attempt + 1}"] if attempt else None
            # ls_provider / ls_model_name and usage_metadata let LangSmith count and price these tokens
            # like a chat call's (checked in feature 2, Section K: 1,200 tokens -> $0.00018). The
            # embeddings API returns no count, so they are our estimate (tokens_estimated).
            async with observability.span(EMBEDDING_MODEL, run_type="embedding", inputs=_embedding_inputs(args, kwargs),
                                          metadata={"label": label, "attempt": attempt + 1, "waited_before_s": round(waited, 1),
                                                    "estimated_tokens": usage.estimate_tokens(characters), "tokens_estimated": True,
                                                    "ls_provider": "google_genai", "ls_model_name": EMBEDDING_MODEL},
                                          tags=tags) as run:
                result = await fn(*args, **kwargs)
                tokens = usage.estimate_tokens(characters)
                # a batch is a list of vectors; one query's result is a single vector (a list of floats)
                batch = isinstance(result, list) and bool(result) and isinstance(result[0], (list, tuple))
                run.add_outputs({"vectors": len(result) if batch else 1,
                                 "usage_metadata": {"input_tokens": tokens, "output_tokens": 0, "total_tokens": tokens}})
            usage.record_embedding(EMBEDDING_MODEL, characters, len(texts))
            return result
        except Exception as e:
            usage.record_embedding(EMBEDDING_MODEL, characters, len(texts), error=e)
            if attempt == RETRY_ATTEMPTS or not _is_retryable(e):
                raise
            waited = RETRY_BASE_DELAY * 2 ** attempt + random.uniform(0, 1)
            print(f"[WARN] {label} failed with a retryable error ({type(e).__name__}). Retry {attempt + 1}/{RETRY_ATTEMPTS} in {waited:.1f}s.")
            await asyncio.sleep(waited)

class _QueryEmbeddingsWithRetry(Embeddings):
    """
    What FAISS uses to embed the query at search time: the shared embeddings
    client, with the same retry as document embedding.
    """
    def __init__(self, inner):
        self.inner = inner

    def embed_documents(self, texts):
        return self.inner.embed_documents(texts)

    def embed_query(self, text):
        return self.inner.embed_query(text)

    async def aembed_query(self, text):
        return await call_with_retry("Query embedding", self.inner.aembed_query, text)

@observability.traced("embed.documents", inputs=lambda a: {"texts": len(a["texts"]), "characters": sum(map(len, a["texts"]))},
                      outputs=lambda vectors: {"vectors": len(vectors)})
async def get_vectors(texts, purpose: str = "pipeline"):
    """
    Returns one document vector per text, in order. Reads cached vectors first and
    embeds only the misses (each distinct text once), then caches the new ones.
    Raises if the embedding API fails. purpose="safety" (feature 3 #93): the misses are embedded only
    while the embedding budget leaves retrieval its share, else usage.EmbeddingBudget is raised.
    """
    if not embeddings_model:
        raise RuntimeError("Embeddings model not loaded.")

    vectors = await cache_service.get_cached_vectors(EMB_CACHE_MODEL, texts)
    cached_flags = [v is not None for v in vectors]
    cache_hits = sum(cached_flags)

    # Wire copies often have identical text, so embed each distinct missing text once
    missing_texts = list(dict.fromkeys(t for t, v in zip(texts, vectors) if v is None))
    if missing_texts and purpose == "safety":
        refusal = usage.safety_embedding_refusal(len(missing_texts))
        if refusal:
            observability.add_totals(safety_embeddings_refused=1)
            raise usage.EmbeddingBudget(refusal)
    if missing_texts:
        # Async client call: the event loop keeps serving other requests while Gemini works
        new_vectors = await call_with_retry(
            "Embedding", embeddings_model.aembed_documents, missing_texts, task_type=DOCUMENT_TASK_TYPE
        )
        new_vectors = [np.asarray(v, dtype=np.float32) for v in new_vectors]
        await cache_service.set_cached_vectors(EMB_CACHE_MODEL, missing_texts, new_vectors)

        embedded = dict(zip(missing_texts, new_vectors))
        vectors = [v if v is not None else embedded[t] for t, v in zip(texts, vectors)]

    duplicates = len(texts) - cache_hits - len(missing_texts)
    # Tokens the cache saved (#35): the texts read from Redis instead of being embedded
    saved = usage.estimate_tokens(sum(len(t) for t, v in zip(texts, cached_flags) if v))
    observability.annotate(from_cache=cache_hits, embedded=len(missing_texts), duplicates=duplicates,
                           estimated_tokens_saved=saved)
    observability.add_totals(vectors_from_cache=cache_hits, embedding_tokens_saved_est=saved)
    print(f"[INFO] Vectors: {len(texts)} texts, {cache_hits} from cache, {len(missing_texts)} embedded, {duplicates} duplicates.")
    return vectors

@observability.traced("embed.query", inputs=lambda a: {"text": a["text"]}, outputs=lambda v: {"dimensions": len(v)})
async def get_query_vector(text, purpose: str = "pipeline"):
    """
    Returns the query's RETRIEVAL_QUERY vector, used to rank articles by relevance.
    Cached under its own task type, so it can never be mixed up with a document vector.
    Raises if the embedding API fails; usage.EmbeddingBudget for a safety call past its budget (#93).
    """
    if not embeddings_model:
        raise RuntimeError("Embeddings model not loaded.")

    [cached] = await cache_service.get_cached_vectors(EMB_QUERY_CACHE_MODEL, [text])
    observability.annotate(from_cache=cached is not None)
    if cached is not None:
        return cached
    if purpose == "safety":
        refusal = usage.safety_embedding_refusal(1)
        if refusal:
            observability.add_totals(safety_embeddings_refused=1)
            raise usage.EmbeddingBudget(refusal)

    vector = await call_with_retry("Query embedding", embeddings_model.aembed_query, text, task_type=QUERY_TASK_TYPE)
    vector = np.asarray(vector, dtype=np.float32)
    await cache_service.set_cached_vectors(EMB_QUERY_CACHE_MODEL, [text], [vector])
    return vector

@observability.traced("index", inputs=lambda a: {"articles": len(a["articles"])},
                      outputs=lambda store: {"chunks": store.index.ntotal if store is not None else 0})
async def build_vector_store(articles):
    """
    Builds and returns a FAISS vector store from cached or newly embedded chunk vectors.
    Returns None if no article has enough text to chunk. Raises AppError if Gemini
    isn't set up or the embedding call fails, so the user sees why.
    """
    if not embeddings_model:
        raise errors.ai_not_configured("embeddings model not loaded")

    # Splitting and the FAISS build are CPU work: run them in a thread so the event loop stays free
    all_chunks = await asyncio.to_thread(chunk_articles, articles)
    if not all_chunks:
        return None

    texts = [chunk.page_content for chunk in all_chunks]
    # The injection scan (feature 3, D #32) runs alongside the embeddings. In enforce mode it may
    # return cleaned copies: their chunks are cut again (no chunk holds the removed text, and the
    # index fills k=10 from what's left, #34) and embedded; unchanged chunks come from the cache.
    async def embed(texts):
        try:
            return await get_vectors(texts)
        except Exception as e:
            raise errors.analysis_failed(e) from e
    vectors, cleaned = await asyncio.gather(embed(texts), safety_articles.clean_articles(articles, text_splitter, "index"))
    if cleaned is not None:
        all_chunks = await asyncio.to_thread(chunk_articles, cleaned)
        if not all_chunks:
            return None
        texts = [chunk.page_content for chunk in all_chunks]
        vectors = await embed(texts)

    # Vectors are precomputed, so FAISS only uses the embeddings client to embed the query at search time
    vector_store = await asyncio.to_thread(
        FAISS.from_embeddings,
        text_embeddings=list(zip(texts, vectors)),
        embedding=_QueryEmbeddingsWithRetry(embeddings_model),
        metadatas=[chunk.metadata for chunk in all_chunks],
    )
    print(f"[INFO] RAG: Built vector store from {len(all_chunks)} chunks.")
    return vector_store

def _retrieval_summary(documents, index_size=None, k=None, cap=None, limit=60):
    """
    One line naming the retrieved chunks, grouped by article in retrieval order:
    '15 chunks from 6 articles: "Tesla renames FSD..." [0, 2, 1] | "Tesla China sales..." [0] | ...'
    With index_size, k and cap it also shows how much of the index was retrieved:
    '10 of 22 chunks (k=10, max 3 per story) from 6 articles: ...', or '(..., whole index)'
    when every chunk is retrieved: then retrieval only decided their order, not which ones the LLM sees.
    """
    # Keyed by URL: two outlets can carry the same headline
    by_article = {}
    for doc in documents:
        url = doc.metadata.get('source', '')
        title = doc.metadata.get('title') or url or "?"
        by_article.setdefault(url, (title, []))[1].append(doc.metadata.get('chunk_index', '?'))
    parts = []
    for title, indexes in by_article.values():
        short = title if len(title) <= limit else title[:limit - 3] + "..."
        parts.append(f'"{short}" {indexes}')
    chunks = "1 chunk" if len(documents) == 1 else f"{len(documents)} chunks"
    if index_size is not None:
        chunks = f"{len(documents)} of {index_size} " + ("chunk" if index_size == 1 else "chunks")
        notes = [f"k={k}"] if k is not None else []
        if cap is not None:
            notes.append(f"max {cap} per story")
        engine = next((doc.metadata["rerank_engine"] for doc in documents if doc.metadata.get("rerank_engine")), None)
        if engine:
            notes.append(f"reranked by {engine}")
        if len(documents) >= index_size:
            notes.append("whole index")
        if notes:
            chunks += f" ({', '.join(notes)})"
    articles = "1 article" if len(by_article) == 1 else f"{len(by_article)} articles"
    return f"{chunks} from {articles}: " + " | ".join(parts)

# Scraped text and titles sit between <articles> and </articles> in the prompt. A page that
# contains one of these tags could end the block early and put its own text outside it, and a
# page with its own "[Source: ...]" line could pass its text off as another outlet's.
# Both are rewritten so they read as plain text.
_ARTICLES_TAG = re.compile(r"<\s*(/?)\s*articles\s*>", re.IGNORECASE)
_SOURCE_HEADER = re.compile(r"\[(\s*source\s*:)", re.IGNORECASE)

def _as_data(text):
    text = _ARTICLES_TAG.sub(lambda m: f"[{m.group(1)}articles]", text)
    return _SOURCE_HEADER.sub(r"(\1", text)

# The query sits in its own <query> block (feature 3 #40). It's escaped like the articles, and a
# <query> tag in it is rewritten too, so the query can't close its block and add text after it.
_QUERY_TAG = re.compile(r"<\s*(/?)\s*query\s*>", re.IGNORECASE)

def as_query(text):
    return _QUERY_TAG.sub(lambda m: f"[{m.group(1)}query]", _as_data(" ".join(str(text or "").split())))

def _header_text(value):
    # One line: a title with a line break would split the [Source: ...] header
    return " ".join(str(value or "").split())

def _published_text(value):
    """
    GNews's '2026-10-09T14:30:00Z' -> '2026-10-09 14:30 UTC', so the model reads the date
    easily. A date without a time stays as it is; anything that can't be parsed is shown as it came.
    """
    text = _header_text(value)
    if not text:
        return "unknown date"
    try:
        if len(text) == 10:
            return date.fromisoformat(text).isoformat()
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return text
    if parsed.tzinfo is None:
        return parsed.strftime("%Y-%m-%d %H:%M")
    return parsed.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

_SPAN_ONLY_FIELDS = set(PROVENANCE_FIELDS) | {"relevance", "rerank_score", "rerank_engine"}

def _with_source_headers(documents):
    """
    Copies of the retrieved chunks with the values DOCUMENT_PROMPT shows in each chunk's header.
    Every chunk gets all three, so a blank or missing value (e.g. no outlet name) reads
    'unknown outlet' instead of breaking the prompt. The text and header values go through
    _as_data, so nothing scraped can close the <articles> block or fake a header.
    The original chunks and their metadata are kept unchanged.
    """
    return [
        # G's provenance fields stay off the copies: they're on the retriever span already, and the answer
        # chain's inputs (these copies) are traced twice per answer (feature 2 C's trace-size budget)
        Document(page_content=_as_data(doc.page_content), metadata={
            **{k: v for k, v in doc.metadata.items() if k not in _SPAN_ONLY_FIELDS},
            "header_title": _as_data(_header_text(doc.metadata.get("title"))) or "untitled",
            "header_outlet": _as_data(_header_text(doc.metadata.get("source_name"))) or "unknown outlet",
            "header_published": _as_data(_published_text(doc.metadata.get("published_at"))),
            # Feature 3 G: the site the text was read from (#51) and how many independent reports
            # carry the story (#52), so a claim only one outlet makes is visible to the model
            "header_site": _as_data(provenance.site_line(doc.metadata)),
            "header_reports": provenance.reports_line(doc.metadata.get("independent_reports")),
        })
        for doc in documents
    ]

def _story(metadata):
    # A theme_id group is one story; an article that isn't in a group is its own story
    theme_id = metadata.get("theme_id", -1)
    return ("theme", theme_id) if theme_id != -1 else ("article", metadata.get("source", ""))

def _cap_per_story(documents, k, cap):
    """
    The best k documents, at most `cap` from one story, in their original order.
    Soft cap: if the other stories can't fill k (a topic with one or two stories), the best
    of the skipped documents fill the rest, so the LLM still gets k chunks.
    """
    taken, skipped, per_story = [], [], {}
    for i, doc in enumerate(documents):
        if len(taken) == k:
            break
        story = _story(doc.metadata)
        if per_story.get(story, 0) < cap:
            per_story[story] = per_story.get(story, 0) + 1
            taken.append(i)
        else:
            skipped.append(i)
    chosen = sorted(taken + skipped[:k - len(taken)])
    return [documents[i] for i in chosen]

def _retrieved_documents(documents):
    """The retriever span's output, in the shape LangSmith shows as documents: each chunk's
    start (the full text is in the LLM run's prompt) and where it came from."""
    return {"documents": [{
        "page_content": doc.page_content[:300] + ("..." if len(doc.page_content) > 300 else ""),
        "metadata": {**{key: doc.metadata.get(key) for key in ("title", "source_name", "published_at", "chunk_index", "theme_id", "source")},
                     # Feature 3 #50: the page version each chunk came from, and its relevance score (#52a). Only the
                     # fields it has, and the final URL only when a redirect changed it (the trace's size, feature 2 #29)
                     **{key: doc.metadata[key] for key in ("site", "fetched_at", "page_hash", "independent_reports", "relevance",
                                                          "rerank_score")
                        if doc.metadata.get(key) is not None},
                     **({"final_url": doc.metadata["final_url"]}
                        if doc.metadata.get("final_url") not in (None, doc.metadata.get("source")) else {})},
        "type": "Document",
    } for doc in documents]}

# --- Reranking (feature 4, Section D) ---

def for_engine(value, engine: str | None, default: str):
    """A setting that is one value for every engine, or one per engine (missing -> default)."""
    if isinstance(value, dict):
        return value.get(engine, default)
    return default if value is None else value


def _doc_key(doc) -> tuple:
    """A chunk's identity across copies: its page, its place in the page, its text."""
    return doc.metadata.get("source"), doc.metadata.get("chunk_index"), doc.page_content


def _order_by_score(scores: list[float]) -> list[int]:
    """Positions, best score first; a tie keeps the search's order."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def _fused_order(scores: list[float]) -> list[int]:
    """Reciprocal rank fusion of the search's order (the positions as given) and the reranker's."""
    reranked_rank = {i: rank for rank, i in enumerate(_order_by_score(scores))}
    fused = [1 / (RRF_K + i + 1) + 1 / (RRF_K + reranked_rank[i] + 1) for i in range(len(scores))]
    return sorted(range(len(scores)), key=lambda i: (-fused[i], i))


def _mmr_order(scores: list[float], vectors: np.ndarray, lambda_mult: float) -> list[int]:
    """
    Maximal marginal relevance over the whole pool: each next chunk scores lambda * relevance -
    (1 - lambda) * its highest cosine to a chunk already picked. Relevance is the reranker's score scaled
    to 0-1 within this topic (min-max), so the result doesn't depend on the engine's scale (A §3.4).
    """
    n = len(scores)
    low, high = min(scores), max(scores)
    relevance = np.array([(s - low) / (high - low) if high > low else 1.0 for s in scores], dtype=np.float32)
    unit = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12)
    picked, left = [], list(range(n))
    closest = np.full(n, -1.0, dtype=np.float32)       # each chunk's highest cosine to the picked ones
    while left:
        values = lambda_mult * relevance[left] - (1 - lambda_mult) * (closest[left] if picked else 0.0)
        best = left[int(np.argmax(values))]             # argmax takes the first of equals: the search's order
        picked.append(best)
        left.remove(best)
        if left:
            closest[left] = np.maximum(closest[left], unit[left] @ unit[best])
    return picked


def _chunk_vectors(vector_store, documents) -> np.ndarray | None:
    """The index's own vectors for these chunks (no embedding call), or None if one can't be found."""
    try:
        position = {}
        for i, doc_id in vector_store.index_to_docstore_id.items():
            stored = vector_store.docstore.search(doc_id)
            if isinstance(stored, Document):
                position[_doc_key(stored)] = i
        return np.vstack([vector_store.index.reconstruct(position[_doc_key(doc)]) for doc in documents]).astype(np.float32)
    except Exception:
        return None


async def _rerank(vector_store, query: str, search_query: str, ranked: list, settings: dict, prompt_type: str) -> tuple[list, dict]:
    """
    The search's ranking reordered by the reranker (rerank_service), with each chunk's score on a copy
    ("rerank_score", "rerank_engine": on the trace, never in the prompt). Returns (ranking, what happened
    for the trace). The search's ranking as it is when reranking is off for this view or can't run.
    """
    setting = settings.get("rerank", "off")
    methods = set(setting.values()) if isinstance(setting, dict) else {setting}
    if not methods <= set(RERANK_METHODS):
        raise ValueError(f"Unknown rerank method for {prompt_type}: {setting!r}")
    planned = for_engine(setting, rerank_service.engine(), "off")
    if methods == {"off"} or not rerank_service.enabled() or not ranked:
        return ranked, {"reranked": False, "method": planned}
    sent = search_query if for_engine(settings.get("rerank_query"), rerank_service.engine(), "plain") == "search" else query
    result = await rerank_service.rerank(sent, [doc.page_content for doc in ranked], label=prompt_type)
    if result is None:
        return ranked, {"reranked": False, "method": planned, "failed": True}
    method = for_engine(setting, result.engine, "off")
    if method == "off":
        return ranked, {"reranked": False, "method": method, "engine": result.engine}
    info = {"reranked": True, "method": method, "engine": result.engine, "model": result.model, "from_cache": result.from_cache,
            "query": "search" if sent != query else "plain"}
    if method == "mmr":
        vectors = await asyncio.to_thread(_chunk_vectors, vector_store, ranked)
        if vectors is None:
            # Can't read the index's vectors (shouldn't happen): the reranker's order, said on the trace
            order, info["method"] = _order_by_score(result.scores), "order (no vectors for mmr)"
        else:
            order = _mmr_order(result.scores, vectors, settings.get("lambda_mult", 0.5))
    elif method == "fusion":
        order = _fused_order(result.scores)
    else:
        order = _order_by_score(result.scores)
    reranked = [Document(page_content=ranked[i].page_content,
                         metadata={**ranked[i].metadata, "rerank_score": round(float(result.scores[i]), 6),
                                   "rerank_engine": result.engine})
                for i in order]
    return reranked, info


@observability.traced("retrieve", run_type="retriever",
                      inputs=lambda a: {"query": a["query"], "view": a["prompt_type"]}, outputs=_retrieved_documents)
async def _retrieve(vector_store, query, prompt_type):
    """
    The chunks for one answer, picked with the prompt type's RETRIEVAL_SETTINGS, then capped
    per story. Ranks the whole index (small: 7-60 chunks measured), because the cap may need
    chunks from beyond the first k. Query embedding is async; the FAISS search runs in a thread.
    Feature 4: while RERANK_MODE=on, the reranker reorders that ranking first (_rerank), so the cap, the
    relevance check's swaps and the answer all follow the reranked order. Then the relevance check
    (feature 3 #52a): in enforce mode a chunk that isn't about the query is swapped for the next one in
    this ranking, under the same cap.
    """
    settings = RETRIEVAL_SETTINGS[prompt_type]
    search_query = query + settings.get("query_suffix", "")
    index_size = vector_store.index.ntotal
    if settings["search"] == "mmr":
        ranked = await vector_store.amax_marginal_relevance_search(
            search_query, k=index_size, fetch_k=index_size, lambda_mult=settings["lambda_mult"])
    else:
        ranked = await vector_store.asimilarity_search(search_query, k=index_size)
    k = retrieval_k(prompt_type)
    pick = lambda pool: _cap_per_story(pool, k, STORY_CAP)
    searched = ranked
    ranked, rerank_info = await _rerank(vector_store, query, search_query, ranked, settings, prompt_type)
    if rerank_info["reranked"]:
        # How much the reranker changed what the answer gets: chunks in its k that the search's k didn't have
        before = {_doc_key(doc) for doc in pick(searched)}
        rerank_info["changed"] = sum(1 for doc in pick(ranked) if _doc_key(doc) not in before)
        observability.add_totals(rerank_changed=rerank_info["changed"])
    documents = await relevance.screen(query, ranked, pick(ranked), pick, where=prompt_type)
    # None of them about the query: "not enough coverage" in enforce mode, before Gemini is called (J #79)
    await relevance.coverage(query, documents, prompt_type,
                             refuse=lambda d: errors.not_enough_coverage(query, prompt_type, f"{prompt_type}: {d.label}"))
    observability.annotate(search=settings["search"], query_suffix=settings.get("query_suffix"), k=k,
                           story_cap=STORY_CAP, index_size=index_size,
                           stories=len({_story(doc.metadata) for doc in documents}), rerank=rerank_info)
    return documents

def source_text(documents) -> str:
    """What the model read from the articles: each chunk's title and text (H #60 compares answers with it)."""
    return "\n".join(f"{doc.metadata.get('title') or ''}\n{doc.page_content}" for doc in documents)

def source_urls(documents) -> list[str]:
    """Every page the chunks came from: the URL GNews listed and, after a redirect, the one read (#67)."""
    urls = []
    for doc in documents:
        for key in ("source", "final_url"):
            url = doc.metadata.get(key)
            if url and url not in urls:
                urls.append(url)
    return urls

def _format_response(response):
    answer = response.get('answer') or ''
    source_documents = response.get('context', [])
    
    sources = []
    seen_urls = set()
    
    for doc in source_documents:
        url = doc.metadata.get('source')
        if url and url not in seen_urls:
            sources.append({
                "title": doc.metadata.get('title'),
                "url": url,
                "published_at": doc.metadata.get('published_at')
            })
            seen_urls.add(url)
    
    return {
        "answer": answer.strip(),
        "sources": sources
    }

async def run_rag_query_with_store(query, vector_store, prompt_type):
    """
    Executes a RAG query using a pre-built vector store.
    Async end to end: query embedding, FAISS search (in a thread) and the Gemini call.
    Raises AppError if the model isn't set up, the call fails or the answer is empty;
    an error is never returned as if it were the answer.
    """
    if not llm:
        raise errors.ai_not_configured("chat model not loaded")
    # Both of these are programming errors, not something the user can fix (-> 500)
    if vector_store is None:
        raise ValueError("run_rag_query_with_store called without a vector store")
    answer = ANSWER_PROMPTS.get(prompt_type)
    if answer is None or prompt_type not in RETRIEVAL_SETTINGS:
        raise ValueError(f"Unknown prompt type: {prompt_type!r}")

    prompt, marker = answer_prompt(answer)
    # Why the model stopped (feature 3 #66): MAX_TOKENS means the answer reached its cap. Read off the
    # model's reply on its way to the text parser; a stand-in that returns text leaves it empty.
    finish = {}

    def note_finish(message):
        finish["reason"] = gemini.finish_reason(message)
        return message

    async def retrieve_and_answer():
        documents = await _retrieve(vector_store, query, prompt_type)
        # The prompt gets copies with header values; the answer's sources come from the originals.
        # run_name: the chain is traced as "generate" under its view's span, not as an unnamed
        # stuff_documents_chain (the report and timeline traces looked the same, Section A2)
        inputs = {"input": as_query(query), "context": _with_source_headers(documents), **({"canary": marker} if marker else {})}
        answer = await qa_chain.ainvoke(inputs, config={"run_name": "generate", "tags": [prompt_type]})
        return documents, answer

    search = RETRIEVAL_SETTINGS[prompt_type]["search"]
    print(f"[INFO] RAG: Invoking chain with query: '{privacy.for_log(query)}' for type: '{prompt_type}' ({search} search)")
    # The view's span: retrieval and the answer, under the request (#19, #22). Its metadata names
    # the prompt and settings (#39); LangSmith passes it down, so the LLM run carries it too.
    versions = {**prompt_metadata(prompt_type, answer),
                "document_prompt_version": prompts.version_of(DOCUMENT_PROMPT.template), "config_version": CONFIG_VERSION}
    observability.add_totals(prompt_version=versions["prompt_version"], config_version=CONFIG_VERSION)
    async with observability.span(prompt_type, inputs={"query": query, "view": prompt_type},
                                  metadata={**versions, "chat_model": CHAT_MODEL, "fallback_model": FALLBACK_CHAT_MODEL,
                                            **model_versions.trace_metadata(CHAT_MODEL, FALLBACK_CHAT_MODEL),
                                            "thinking_level": model_setting(CHAT_MODEL, "thinking_level", THINKING_LEVEL),
                                            "timeout_s": CHAT_TIMEOUT_SECONDS,
                                            "attempts": CHAT_ATTEMPTS, "deadline_s": CHAT_DEADLINE_SECONDS},
                                  tags=["answer"]) as run:
        # Raises "today's AI limit" (503) at once when both models' daily quota is used up (#34)
        # The view's output cap is bound on the call (#66)
        model = with_cap(pick_chat_model(llm, llm_fallback_only), prompt_type)
        qa_chain = create_stuff_documents_chain(model | BLOCK_CHECK | RunnableLambda(note_finish, name="finish_reason"), prompt,
                                                document_prompt=DOCUMENT_PROMPT)
        try:
            # One deadline for retrieval and the answer, as before
            documents, answer = await asyncio.wait_for(retrieve_and_answer(), CHAT_DEADLINE_SECONDS)
        except gemini.GeminiBlocked as e:
            # Gemini's filter blocked the prompt (422) or the answer (502), feature 3 #47. Not retried,
            # not sent to the fallback: the same articles would be blocked again.
            run.add_tags(["gemini_blocked"])
            gemini.record_block(e, where=prompt_type)
            raise e.app_error(prompt_type) from e
        except errors.AppError:
            # A refusal with its own message (not enough coverage, J #79): passed on as it is
            raise
        except Exception as e:   # a missed deadline is a TimeoutError -> "took too long" (504)
            if isinstance(e, TimeoutError):
                run.add_tags(["timeout"])
                # The attempt the deadline cut off would stay "pending" in LangSmith (Section L)
                usage.forget(observability.close_open_llm_runs(DEADLINE_CANCELLED))
            raise errors.report_failed(e, prompt_type) from e

        summary = _retrieval_summary(documents, vector_store.index.ntotal, retrieval_k(prompt_type), STORY_CAP)
        print(f"[INFO] RAG [{prompt_type}, {search}]: Retrieved {summary}")
        # The request's canary in the answer: withheld in enforce mode, cut out in monitor (D #36)
        answer = await canary.check_text(answer or "", marker, where="answer", prompt_type=prompt_type)
        # Contact details the sources don't contain: masked in enforce mode (H #60). The article's own
        # (a helpline, a tip line) are its news and stay.
        answer = await privacy.screen_answer(answer, source_text(documents), where=prompt_type)
        result = _format_response({"answer": answer, "context": documents})
        # For the output guard (feature 3 I): the pages the answer may link to, and why the model stopped
        result["source_urls"] = source_urls(documents)
        result["finish_reason"] = finish.get("reason")
        run.add_outputs({"answer_chars": len(result["answer"]), "sources": len(result["sources"]), "chunks": len(documents),
                         **({"finish_reason": finish["reason"]} if finish.get("reason") else {})})
        if not result["answer"]:
            raise errors.empty_report(prompt_type)
        # Does it say what its chunks say, and what kind of news is it (feature 3 J): the notes to show
        # under it (enforce), the scores on the trace. Never raises.
        result["notes"] = (await faithfulness.check_answer(prompt_type, result["answer"], faithfulness.rows_of(documents)))["notes"]
        # The free code checks on this answer (Section I): feedback on the trace, never an error
        online_checks.answer(prompt_type, result["answer"], documents, list(vector_store.docstore._dict.values()),
                             retrieval_k(prompt_type), STORY_CAP)
        return result