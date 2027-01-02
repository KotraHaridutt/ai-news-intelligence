// The page's script. Feature 3 #70 moved it out of templates/index.html so the Content-Security-Policy
// can allow only this file: no inline script, no onclick="" attributes (wireButtons, at the bottom).
// Loaded at the end of <body>, after the elements it uses. Client build wxkwsdmu1.

// ===================== Hooks for the page's other scripts (feature 6) =====================
// updates.js, recap.js and digest.js load after this file and add their parts here, so they don't edit it.
// They may also use its functions (apiRequest, textEl, appendStories, ...). A hook that fails is logged and
// skipped: a broken extra must never take the report or the Following list down with it.
//   followingRow(entry, li)     a topic's row was drawn, before its buttons
//   followingShown(followed)    the whole list was drawn (also when it's empty)
//   updateShown(data)           a topic was opened: a check's result, or {watch_id, query} from openTopic
//   updateHidden()              the update view was closed
//   reportCleared()             Analyze was pressed: the report on screen is gone (feature 7)
//   reportShown(report)         a new report is on screen: {query, answerId}; answerId is null if it wasn't saved
const pageHooks = { followingRow: [], followingShown: [], updateShown: [], updateHidden: [], reportCleared: [], reportShown: [] };
function onPage(name, hook) { pageHooks[name].push(hook); }
function runHooks(name, ...args) {
    for (const hook of pageHooks[name]) {
        try { hook(...args); } catch (error) { console.error(`${name} hook failed:`, error); }
    }
}

// Only absolute http(s) URLs become links; javascript:, data: and anything unparseable don't
function safeUrl(url) {
    try {
        const parsed = new URL(url);
        return (parsed.protocol === "http:" || parsed.protocol === "https:") ? parsed.href : null;
    } catch (e) {
        return null;
    }
}

// Builds a link with DOM methods. Titles come from news sites, so they are set with
// textContent and can never be parsed as HTML. Unsafe URLs are shown as plain text.
function makeLink(url, text, className) {
    const href = safeUrl(url);
    const el = document.createElement(href ? "a" : "span");
    el.className = className;
    el.textContent = text || href || "Untitled";
    if (href) {
        el.setAttribute("href", href);
        el.setAttribute("target", "_blank");
        // noopener: the opened page can't control this tab through window.opener
        el.setAttribute("rel", "noopener noreferrer");
    }
    return el;
}

// A small element with text (never HTML) and classes
function textEl(tag, text, className) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    el.textContent = text;
    return el;
}

// A full build takes ~30 s and the server gives the AI step at most 95 s, so a slow
// request still gets the server's own message first. After this long it is given up.
const REQUEST_TIMEOUT_MS = 150000;

// The message to show for an error response. The server sends a user-friendly
// message as {"detail": "..."} for every failure it knows about; a response without
// one comes from somewhere else (e.g. Render's proxy while the server is starting).
function friendlyError(status, detail) {
    if (typeof detail === "string" && detail.trim()) return detail;
    if (status === 502 || status === 503 || status === 504) {
        return "The server is starting up or busy. Please wait a few seconds and try again.";
    }
    return "Something went wrong on our side. Please try again.";
}

// Feature 3 Q #122: a safety refusal or limit isn't a fault, so it doesn't look like one. Each kind the
// server names gets its own box and title; anything else is the red error box.
const COUNTDOWN_MAX_SECONDS = 600;   // a longer wait is a day's limit: its message says when it resets
const DAILY_LIMIT_TITLE = "Daily limit reached";
const ERROR_KINDS = {
    refused: { title: "This topic wasn't searched", box: "border-amber-300 bg-amber-50 text-amber-900" },
    coverage: { title: "Not enough coverage", box: "border-amber-300 bg-amber-50 text-amber-900" },
    limit: { title: "Please wait a moment", box: "border-blue-200 bg-blue-50 text-blue-800" },
    withheld: { title: "Answer held back", box: "border-red-300 bg-red-50 text-red-700" },
};
const ERROR_BOX = "border-red-300 bg-red-50 text-red-700";
const REPORT_ID = /^[A-Za-z0-9_-]{22}$/;
let countdownTimer = null;

// error: the ShownError, when there is one: its kind, a limit's wait and a refusal's report id
function showError(message, error) {
    const errorEl = document.getElementById("error");
    const kind = error && Object.prototype.hasOwnProperty.call(ERROR_KINDS, error.kind) ? ERROR_KINDS[error.kind] : null;
    errorEl.className = `mt-6 p-4 border rounded-lg ${kind ? kind.box : ERROR_BOX}`;
    errorEl.classList.remove("hidden");
    // textContent, not innerHTML: server text is shown as text, never parsed as HTML. A plain error is the
    // message alone, as before; a kind gets its title above the message.
    errorEl.innerHTML = "";              // clears the last error's parts (an empty string: nothing is parsed)
    const wait = error && error.kind === "limit" && Number.isInteger(error.retryAfter) ? error.retryAfter : 0;
    if (kind) {
        errorEl.appendChild(textEl("p", wait > COUNTDOWN_MAX_SECONDS ? DAILY_LIMIT_TITLE : kind.title, "font-semibold mb-1"));
        errorEl.appendChild(textEl("p", message));
    } else {
        errorEl.textContent = message;
    }
    if (countdownTimer) { clearTimeout(countdownTimer); countdownTimer = null; }
    if (wait > 0 && wait <= COUNTDOWN_MAX_SECONDS) {
        errorEl.appendChild(countdown(wait));
    }
    if (error && typeof error.reportId === "string" && REPORT_ID.test(error.reportId)) {
        errorEl.appendChild(reportLink(error.reportId));
    }
}

// Q #122: "You can try again in 12 seconds", counting down from the server's Retry-After
function countdown(seconds) {
    const el = textEl("p", "", "mt-2 text-sm");
    let left = seconds;
    const tick = () => {
        el.textContent = left > 0 ? `You can try again in ${left} second${left === 1 ? "" : "s"}.` : "You can try again now.";
        if (left-- > 0) countdownTimer = setTimeout(tick, 1000);
    };
    tick();
    return el;
}

// Q #123: one click sends the refusal to the review queue; the server puts it on the refusal's trace
function reportLink(reportId) {
    const wrap = document.createElement("div");
    wrap.className = "mt-2 text-sm";
    const button = textEl("button", "Wrongly refused? Let us know", "underline hover:no-underline");
    button.onclick = async () => {
        button.disabled = true;
        try {
            await apiRequest("POST", "/api/feedback/refusal", { report_id: reportId });
            wrap.innerHTML = "";
            wrap.appendChild(textEl("span", "Thanks, it's been sent for review."));
        } catch (error) {
            button.disabled = false;
            wrap.appendChild(textEl("p", messageFor(error), "mt-1"));
        }
    };
    wrap.appendChild(button);
    return wrap;
}

// Q #122: a note under an answer (statements not matched to the articles, the kind of news, a cut answer)
const NOTE_CLASS = "mt-3 text-sm text-gray-700 border-l-4 border-amber-300 bg-amber-50 px-3 py-2 rounded";

// Q #122: what the safety checks took out of an article, when the answer quotes it, shown in grey.
// The HTML is the server's (escaped, allowlisted), and the marker's text holds no "<" or "]".
const REMOVED_MARKER = /\[removed: [^\]<]{1,80}\]/g;
function withGreyMarkers(html) {
    return typeof html === "string" ? html.replace(REMOVED_MARKER, m => `<span class="text-gray-400 italic">${m}</span>`) : html;
}

function hideError() {
    if (countdownTimer) { clearTimeout(countdownTimer); countdownTimer = null; }
    document.getElementById("error").classList.add("hidden");
    document.getElementById("notice").classList.add("hidden");
}

// A message that isn't an error (e.g. "Link copied")
function showNotice(message) {
    const el = document.getElementById("notice");
    el.textContent = message;
    el.classList.remove("hidden");
}

// The three views of a topic: where each one's answer comes from and how it is shown
const VIEWS = {
    report: {
        endpoint: "/query", field: "summary_html", title: "Intelligence Report",
        loading: "Analyzing... This can take a moment for a new topic.",
        empty: "The AI couldn't write the report. Please try again.",
    },
    timeline: {
        endpoint: "/api/timeline", field: "timeline_html", title: "Timeline",
        loading: "Writing the timeline...",
        empty: "The AI couldn't write the timeline. Please try again.",
    },
    contradictions: {
        endpoint: "/api/contradictions", field: "analysis_html", title: "Conflicting Reports",
        loading: "Looking for conflicting reports...",
        empty: "The AI couldn't write the analysis of conflicting reports. Please try again.",
    },
};

let busy = false;          // a request is running: Analyze, the tabs and Follow wait for it
let shownQuery = null;     // the topic of the report on screen; the tabs ask about this one
let answers = {};          // view -> {html, sources, answerId}, kept until the next Analyze
let activeView = "report";
let currentUpdate = null;  // the check result on screen (its watch_id opens the story log)
// answers[view] and the check on screen also keep their rating: {answerId, canRate, rating}

// An error whose message is meant for the user. Any other error is a bug in this page.
// status: the HTTP status, when the server sent one (a 404 on a check means the topic expired)
// ref: the server's reference for this error (the end of its trace id), shown with the
// message so a reported error can be found in the server's traces
// kind, retryAfter, reportId (feature 3 Q #122, #123): how to show it, a limit's wait, a refusal's report id
class ShownError extends Error {
    constructor(message, status, ref, extra) {
        super(message); this.status = status; this.ref = ref;
        Object.assign(this, { kind: null, retryAfter: null, reportId: null }, extra || {});
    }
}

// Only the expected shape (8 hex characters) is shown: anything else in "ref" is ignored
const REF = /^[0-9a-f]{8}$/;

function messageFor(error) {
    if (error instanceof ShownError) {
        return typeof error.ref === "string" && REF.test(error.ref) ? `${error.message} (Ref: ${error.ref})` : error.message;
    }
    console.error(error);
    return "Something went wrong on our side. Please try again.";
}

// One request to our API, shared by every call on the page: the 150 s timeout, network
// errors, the server's own error messages and invalid JSON are handled here once.
// Returns the parsed response, or throws a ShownError with the message to show.
async function apiRequest(method, endpoint, body) {
    // Gives up on a request that hangs (e.g. a dropped connection) instead of waiting forever
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
    const options = { method, signal: controller.signal };
    if (body !== undefined) {
        options.headers = { "Content-Type": "application/json" };
        options.body = JSON.stringify(body);
    }
    let response, responseText;
    try {
        response = await fetch(endpoint, options);
        responseText = await response.text();
    } catch (networkError) {
        console.error("Network error:", networkError);
        throw new ShownError(networkError.name === "AbortError"
            ? "The request took too long. Please try again."
            : "Couldn't reach the server. Check your internet connection and try again.");
    } finally {
        clearTimeout(timer);
    }

    let data = null;
    try {
        data = JSON.parse(responseText);
    } catch (parseError) {
        console.error("Failed to parse JSON:", responseText);
    }
    if (!response.ok) {
        // Our errors look like {"detail": "No news from the last 2 days was found for ...", "ref": "1a2b3c4d"}
        throw new ShownError(friendlyError(response.status, data && data.detail), response.status, data && data.ref,
            data ? { kind: typeof data.kind === "string" ? data.kind : null,
                     retryAfter: Number.isInteger(data.retry_after) ? data.retry_after : null,
                     reportId: typeof data.report_id === "string" ? data.report_id : null } : null);
    }
    if (data === null) {
        // The raw response is in the console (logged above) for debugging
        throw new ShownError("The server sent an unexpected response. Please try again.");
    }
    if (data.error) throw new ShownError(data.error);
    return data;
}

// The three views send {"query": ...}
function postQuery(endpoint, query) {
    return apiRequest("POST", endpoint, { query });
}

function setBusy(on, loadingText) {
    busy = on;
    document.getElementById("analyze-btn").disabled = on;
    for (const view of Object.keys(VIEWS)) document.getElementById(`tab-${view}`).disabled = on;
    document.getElementById("log-btn").disabled = on;
    const loading = document.getElementById("loading");
    if (on) {
        document.getElementById("follow-btn").disabled = true;
        document.getElementById("loading-text").textContent = loadingText;
        loading.classList.remove("hidden");
    } else {
        loading.classList.add("hidden");
        refreshFollowButton();
    }
}

// --- Dates ---
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

// '2026-10-12T14:59:09Z' -> '12 Oct' (or '12 Oct 14:59' with the time), in UTC; '' if unreadable
function formatDate(iso, withTime) {
    const d = new Date(iso);
    if (!iso || isNaN(d.getTime())) return "";
    const day = `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]}`;
    if (!withTime) return day;
    const pad = n => String(n).padStart(2, "0");
    return `${day} ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`;
}

// '22 h ago', '3 days ago'
function timeAgo(iso) {
    const d = new Date(iso);
    if (!iso || isNaN(d.getTime())) return "";
    const minutes = Math.max(0, Math.round((Date.now() - d.getTime()) / 60000));
    if (minutes < 1) return "just now";
    if (minutes < 60) return `${minutes} min ago`;
    const hours = Math.round(minutes / 60);
    if (hours < 48) return `${hours} h ago`;
    return `${Math.round(hours / 24)} days ago`;
}

function markTabs(active) {
    for (const view of Object.keys(VIEWS)) {
        const tab = document.getElementById(`tab-${view}`);
        const selected = view === active;
        tab.setAttribute("aria-selected", selected ? "true" : "false");
        tab.className = "px-4 py-2 -mb-px border-b-2 disabled:opacity-50 disabled:cursor-not-allowed " + (selected
            ? "border-blue-600 text-blue-700 font-semibold"
            : "border-transparent text-gray-600 hover:text-blue-700");
    }
}

// Shows a loaded answer: its text, its notes (e.g. cut at the length limit) and its own cited sources,
// each with its date. The text is HTML from the server, which escaped any raw HTML in the answer and
// kept only the tags markdown makes (feature 3 #69); the notes are set as text.
function renderView(view) {
    const { html, sources, notes } = answers[view];
    activeView = view;
    markTabs(view);
    document.getElementById("view-title").textContent = VIEWS[view].title;
    const summaryEl = document.getElementById("summary");
    summaryEl.innerHTML = `
        <div class="prose max-w-none">
            ${withGreyMarkers(html)}
        </div>
    `;
    for (const note of Array.isArray(notes) ? notes : []) {
        if (typeof note === "string" && note) summaryEl.appendChild(textEl("p", note, NOTE_CLASS));
    }
    const ratingEl = document.getElementById("rating");
    ratingEl.innerHTML = "";
    if (answers[view].answerId && answers[view].canRate) ratingEl.appendChild(ratingBar(answers[view]));
    const citedSourcesEl = document.getElementById("cited-sources");
    citedSourcesEl.innerHTML = "";
    if (sources && sources.length > 0) {
        sources.forEach(item => {
            const li = document.createElement("li");
            li.appendChild(makeLink(item.url, item.title, "text-blue-600 underline"));
            const date = formatDate(item.published_at);
            if (date) li.appendChild(textEl("span", ` · ${date}`, "text-gray-500"));
            citedSourcesEl.appendChild(li);
        });
    } else {
        citedSourcesEl.innerHTML = "<li>No specific sources were cited.</li>";
    }
}

// Related Links come with the report and stay the same in every view. A link that
// stands for a group of articles on one story says how many covered it.
function renderRelatedLinks(links) {
    const relatedLinksEl = document.getElementById("related-links");
    relatedLinksEl.innerHTML = "";
    if (links && links.length > 0) {
        links.forEach(item => {
            const card = document.createElement("div");
            card.className = "p-3 border rounded-lg bg-white text-sm shadow-sm";
            card.appendChild(makeLink(item.url, item.title, "font-medium text-blue-700 hover:underline"));
            const source = document.createElement("p");
            source.className = "text-gray-500 text-xs mt-1";
            const inGroup = item.articles_in_group;
            const count = inGroup > 1 ? `${inGroup} articles` : "";
            source.textContent = [item.source || "", count].filter(Boolean).join(" · ");
            card.appendChild(source);
            relatedLinksEl.appendChild(card);
        });
    } else {
        relatedLinksEl.innerHTML = "<p>No related links found.</p>";
    }
}

// Analyze: a new topic. Shows its report and resets the Timeline and Contradictions tabs.
async function fetchNews() {
    const query = document.getElementById("query").value.trim();
    const button = document.getElementById("analyze-btn");
    const resultDiv = document.getElementById("result");

    // A request is already running (Analyze and the tabs are disabled until it finishes)
    if (busy) return;

    hideError();
    if (!query) return showError("Please enter a topic first.");

    setBusy(true, VIEWS.report.loading);
    button.textContent = "Analyzing...";
    resultDiv.classList.add("hidden");
    hideUpdate();

    // Clear the old topic: its answers, report and links
    answers = {};
    shownQuery = null;
    document.getElementById("summary").innerHTML = "";
    document.getElementById("rating").innerHTML = "";
    document.getElementById("cited-sources").innerHTML = "";
    document.getElementById("related-links").innerHTML = "";
    runHooks("reportCleared");

    try {
        const data = await postQuery(VIEWS.report.endpoint, query);
        console.log("Received data:", data); // Good for debugging
        // The server reports an empty answer as an error, so this shouldn't happen
        if (!data.summary_html) throw new ShownError(VIEWS.report.empty);

        answers.report = { html: data.summary_html, sources: data.cited_sources, notes: data.answer_notes,
                           answerId: data.answer_id || null, canRate: data.can_rate === true };
        renderView("report");
        renderRelatedLinks(data.related_links);
        // Only a fully drawn report makes this the topic the tabs ask about. When the server
        // took personal data out of it (feature 3 #58), the tabs and Follow use its version,
        // so the email or phone number isn't sent again or kept in the followed list.
        const cleaned = data.query_notice && typeof data.query === "string" && data.query.trim();
        shownQuery = cleaned ? data.query : query;
        resultDiv.classList.remove("hidden");
        if (data.query_notice) showNotice(data.query_notice);
        runHooks("reportShown", { query: shownQuery, answerId: answers.report.answerId });
    } catch (error) {
        answers = {};
        showError(messageFor(error), error);
    } finally {
        // Runs on every path (success, error, network failure), so the button always comes back
        setBusy(false);
        button.textContent = "Analyze";
    }
}

// A tab: shows that view of the topic on screen. The first click asks the server;
// after that the kept answer is shown without a new request.
async function showView(view) {
    if (busy || shownQuery === null || !VIEWS[view]) return;
    hideError();
    if (answers[view]) return renderView(view);

    const previous = activeView;
    setBusy(true, VIEWS[view].loading);
    try {
        const data = await postQuery(VIEWS[view].endpoint, shownQuery);
        const html = data[VIEWS[view].field];
        if (!html) throw new ShownError(VIEWS[view].empty);
        answers[view] = { html, sources: data.cited_sources, notes: data.answer_notes, answerId: data.answer_id || null,
                          canRate: data.can_rate === true };
        renderView(view);
    } catch (error) {
        // The view that was on screen stays (or is drawn again, if this one failed halfway
        // through drawing). Nothing is kept, so clicking the tab again retries.
        delete answers[view];
        if (activeView !== previous) renderView(previous);
        showError(messageFor(error), error);
    } finally {
        setBusy(false);
    }
}

// ===================== Following a topic (feature 1) =====================
// The followed topics live in this browser (no login): [{watch_id, query, last_checked_at,
// expired}]. Storage can be unavailable (private mode, blocked, full); the page then keeps
// the list for this visit only.
const FOLLOW_STORAGE_KEY = "aiNews.followed.v1";
const WATCH_ID = /^[A-Za-z0-9_-]{22}$/;

function loadFollowed() {
    try {
        const list = JSON.parse(localStorage.getItem(FOLLOW_STORAGE_KEY) || "[]");
        return Array.isArray(list)
            ? list.filter(f => f && typeof f.query === "string" && WATCH_ID.test(f.watch_id || ""))
            : [];
    } catch (e) {
        return [];
    }
}

function saveFollowed() {
    try {
        localStorage.setItem(FOLLOW_STORAGE_KEY, JSON.stringify(followed));
    } catch (e) {
        // Storage unavailable: the list still works until the page is closed
    }
}

let followed = loadFollowed();

const normalizeTopic = q => String(q || "").split(/\s+/).filter(Boolean).join(" ").toLowerCase();
const followedEntry = id => followed.find(f => f.watch_id === id);
const followedTopic = query => followed.find(f => normalizeTopic(f.query) === normalizeTopic(query));

// Under the report: "Follow this topic", or why it can't be followed
function refreshFollowButton() {
    const button = document.getElementById("follow-btn");
    const note = document.getElementById("follow-note");
    if (shownQuery === null) return;
    if (followedTopic(shownQuery)) {
        button.textContent = "Following ✓";
        button.disabled = true;
        note.textContent = "Use Check in the Following list to see only what's new.";
    } else if (!answers.report || !answers.report.answerId) {
        button.textContent = "Follow this topic";
        button.disabled = true;
        note.textContent = "Following isn't available for this report right now.";
    } else {
        button.textContent = "Follow this topic";
        button.disabled = busy;
        note.textContent = "Come back later and see only what's new.";
    }
}

function renderFollowing() {
    const section = document.getElementById("following");
    const list = document.getElementById("following-list");
    list.innerHTML = "";
    if (followed.length === 0) {
        section.classList.add("hidden");
        return runHooks("followingShown", followed);
    }
    section.classList.remove("hidden");
    const button = (label, onClick, className) => {
        const b = textEl("button", label, className || "text-blue-700 hover:underline");
        b.onclick = onClick;
        return b;
    };
    for (const entry of followed) {
        const li = document.createElement("li");
        li.className = "py-2 flex flex-wrap items-center gap-x-4 gap-y-1";
        li.appendChild(textEl("span", entry.query, "font-medium"));
        const status = entry.expired
            ? "expired"
            : (entry.last_checked_at ? `checked ${timeAgo(entry.last_checked_at)}` : "not checked yet");
        const statusEl = textEl("span", status, entry.expired ? "text-red-700" : "text-gray-500");
        li.appendChild(statusEl);
        runHooks("followingRow", entry, li, statusEl);
        if (!entry.expired) {
            li.appendChild(button("Check for updates", () => checkTopic(entry.watch_id),
                "bg-blue-600 text-white px-3 py-1 rounded hover:bg-blue-700"));
            li.appendChild(button("Copy link", () => copyFollowLink(entry.watch_id)));
        }
        li.appendChild(button(entry.expired ? "Remove" : "Stop following", () => stopFollowing(entry.watch_id),
            "text-gray-600 hover:underline"));
        list.appendChild(li);
    }
    runHooks("followingShown", followed);
}

// Follow: saves the report on screen (and the other views already opened) as the
// starting point. Later checks show only what these answers didn't contain.
async function followTopic() {
    if (busy || shownQuery === null || !answers.report || !answers.report.answerId) return;
    hideError();
    const answerIds = {};
    for (const view of Object.keys(VIEWS)) {
        if (answers[view] && answers[view].answerId) answerIds[view] = answers[view].answerId;
    }
    setBusy(true, "Following this topic...");
    try {
        const data = await apiRequest("POST", "/api/follow", { query: shownQuery, answer_ids: answerIds });
        if (!WATCH_ID.test(data.watch_id || "")) throw new ShownError("The server sent an unexpected response. Please try again.");
        followed = followed.filter(f => f.watch_id !== data.watch_id);
        followed.push({ watch_id: data.watch_id, query: data.query || shownQuery, last_checked_at: null, followed_at: data.created_at });
        saveFollowed();
        renderFollowing();
        showNotice(`Following "${data.query || shownQuery}". Use Check for updates to see only what's new since this report.`);
    } catch (error) {
        showError(messageFor(error), error);
    } finally {
        setBusy(false);
    }
}

// Check for updates: only what's new since the last look
async function checkTopic(watchId) {
    const entry = followedEntry(watchId);
    if (busy || !entry) return;
    hideError();
    setBusy(true, `Checking "${entry.query}" for updates...`);
    try {
        const data = await apiRequest("POST", `/api/follow/${encodeURIComponent(watchId)}/check`);
        entry.last_checked_at = data.checked_at || new Date().toISOString();
        entry.expired = false;
        saveFollowed();
        renderUpdate(data);
    } catch (error) {
        if (error instanceof ShownError && error.status === 404) {
            // Expired on the server (30 days without a visit) or a bad link: offer to remove it
            entry.expired = true;
            saveFollowed();
        }
        showError(messageFor(error), error);
    } finally {
        renderFollowing();
        setBusy(false);
    }
}

async function stopFollowing(watchId) {
    if (busy || !followedEntry(watchId)) return;
    hideError();
    // Removed from this browser at once; the server copy is deleted too, or expires by itself
    followed = followed.filter(f => f.watch_id !== watchId);
    saveFollowed();
    renderFollowing();
    refreshFollowButton();
    if (currentUpdate && currentUpdate.watch_id === watchId) hideUpdate();
    try {
        await apiRequest("DELETE", `/api/follow/${encodeURIComponent(watchId)}`);
    } catch (error) {
        if (!(error instanceof ShownError && error.status === 404)) {
            showNotice("Removed from this browser. The server couldn't be reached, so the topic's saved history will expire on its own after 30 days.");
        }
    }
}

// A link that adds the followed topic to another browser's list
function followLink(watchId) {
    return `${location.origin}${location.pathname}?follow=${encodeURIComponent(watchId)}`;
}

async function copyFollowLink(watchId) {
    const entry = followedEntry(watchId);
    if (!entry) return;
    hideError();
    let link;
    try {
        link = followLink(watchId);
        await navigator.clipboard.writeText(link);
        showNotice(`Link copied. Open it in another browser to follow "${entry.query}" there.`);
    } catch (e) {
        showNotice(link ? `Copy this link to follow "${entry.query}" in another browser: ${link}` : "Couldn't make a link here.");
    }
}

// Opening the page with ?follow=<id> adds that topic to this browser's list. The digest's links end with &open=1:
// updates.js then also opens the topic (it loads after this file, so the id waits here)
let topicToOpen = null;

async function openFollowLink() {
    let watchId = null, open = false;
    try {
        const params = new URLSearchParams(location.search);
        watchId = params.get("follow");
        open = params.get("open") === "1";
        if (watchId !== null) history.replaceState(null, "", location.pathname);
    } catch (e) {
        return;
    }
    if (watchId === null) return;
    if (!WATCH_ID.test(watchId)) {
        return showError("This follow link is incomplete. Copy the whole link again, or follow the topic yourself.");
    }
    if (followedEntry(watchId)) {
        if (open) topicToOpen = watchId;
        return;
    }
    setBusy(true, "Opening the followed topic...");
    try {
        const data = await apiRequest("GET", `/api/follow/${encodeURIComponent(watchId)}`);
        followed.push({ watch_id: watchId, query: data.query, last_checked_at: data.checks ? data.last_checked_at : null });
        saveFollowed();
        renderFollowing();
        if (open) topicToOpen = watchId;
        showNotice(`"${data.query}" is now in your Following list.`);
    } catch (error) {
        showError(messageFor(error), error);
    } finally {
        setBusy(false);
    }
}

// --- The update view ---

function hideUpdate() {
    currentUpdate = null;
    document.getElementById("update-view").classList.add("hidden");
    document.getElementById("story-log").classList.add("hidden");
    runHooks("updateHidden");
}

function linkList(links) {
    const ul = document.createElement("ul");
    ul.className = "list-disc ml-5 space-y-1 text-sm";
    for (const item of links || []) {
        const li = document.createElement("li");
        li.appendChild(makeLink(item.url, item.title, "text-blue-600 underline"));
        const meta = [item.source_name, formatDate(item.published_at)].filter(Boolean).join(", ");
        if (meta) li.appendChild(textEl("span", ` (${meta})`, "text-gray-500"));
        ul.appendChild(li);
    }
    return ul;
}

// HTML from the server: summaries and new facts went through markdown2 safe_mode (escaped) and the
// nh3 allowlist, with links only to that story's own articles (feature 3 #67, #69)
function serverHtml(html) {
    const div = document.createElement("div");
    div.className = "prose max-w-none my-2";
    div.innerHTML = withGreyMarkers(html);
    return div;
}

function storyCard() {
    const card = document.createElement("div");
    card.className = "p-4 border rounded-lg bg-white shadow-sm";
    return card;
}

// A result's new stories and updates as cards: a check's result, or a stored one (feature 6)
function appendStories(body, data) {
    const newStories = data.new_stories || [];
    const updates = data.updates || [];
    if (newStories.length) {
        body.appendChild(textEl("h3", `New stories (${newStories.length})`, "font-semibold"));
        for (const story of newStories) {
            const card = storyCard();
            const first = (story.links || [])[0] || {};
            card.appendChild(makeLink(first.url, story.title, "font-medium text-blue-700 hover:underline"));
            const count = `${story.articles} ${story.articles === 1 ? "article" : "articles"}`;
            card.appendChild(textEl("p", [(story.outlets || []).join(", "), count].filter(Boolean).join(" · "), "text-xs text-gray-500 mt-1"));
            if (story.related_to) {
                card.appendChild(textEl("p", `Related to: ${story.related_to.title}`, "text-xs text-gray-600 mt-1"));
            }
            card.appendChild(story.summary_html
                ? serverHtml(story.summary_html)
                : textEl("p", "No summary: the AI couldn't check this story. The articles are linked below.", "text-sm text-gray-600 my-2"));
            card.appendChild(linkList(story.links));
            body.appendChild(card);
        }
    }

    if (updates.length) {
        body.appendChild(textEl("h3", `Updates on stories you've seen (${updates.length})`, "font-semibold"));
        for (const update of updates) {
            const card = storyCard();
            card.appendChild(textEl("p", update.story_title, "font-medium"));
            if (update.first_seen) card.appendChild(textEl("p", `First seen ${formatDate(update.first_seen)}`, "text-xs text-gray-500 mt-1"));
            card.appendChild(serverHtml(update.new_facts_html));
            card.appendChild(linkList(update.links));
            body.appendChild(card);
        }
    }
}

// What belongs under those cards: that an AI wrote them, and the checks' notes
function appendNotes(body, data) {
    const newStories = data.new_stories || [];
    const updates = data.updates || [];
    if (newStories.some(s => s.summary_html) || updates.length) {
        body.appendChild(textEl("p", "Summaries are AI-written from the linked articles.", "text-xs text-gray-500"));
    }
    // Statements that don't match the articles, the kind of news (feature 3 J #80a), as text
    for (const note of Array.isArray(data.answer_notes) ? data.answer_notes : []) {
        if (typeof note === "string" && note) body.appendChild(textEl("p", note, NOTE_CLASS));
    }
}

// The empty update view for a topic. data: a check's result, or just {watch_id, query}
function showUpdateView(data) {
    currentUpdate = data;
    document.getElementById("result").classList.add("hidden");
    document.getElementById("update-view").classList.remove("hidden");
    document.getElementById("story-log").classList.add("hidden");
    document.getElementById("log-btn").textContent = "Story log ▸";
    document.getElementById("update-title").textContent = `What's new: ${data.query}`;
}

// Opens a followed topic without checking it (feature 6: its unread results and recap come from the hooks)
function openTopic(topic) {
    showUpdateView(topic);
    document.getElementById("update-window").textContent = "";
    for (const id of ["update-gap", "update-message"]) document.getElementById(id).classList.add("hidden");
    document.getElementById("update-body").innerHTML = "";
    runHooks("updateShown", topic);
}

function renderUpdate(data) {
    showUpdateView(data);

    const w = data.window || {};
    let windowText = `Covers articles published ${formatDate(w.from, true)} – ${formatDate(w.to_approx, true)} UTC `
        + "(up to the 10 best matches; the news feed runs about 12 hours behind).";
    if (data.reused) windowText += ` Shown from the last check, ${timeAgo(data.checked_at)}.`;
    document.getElementById("update-window").textContent = windowText;

    const gapEl = document.getElementById("update-gap");
    if (w.gap_not_covered) {
        gapEl.textContent = `Your last check was a while ago: articles published between ${formatDate(w.gap_not_covered.from, true)} `
            + `and ${formatDate(w.gap_not_covered.to, true)} UTC couldn't be searched.`;
        gapEl.classList.remove("hidden");
    } else {
        gapEl.classList.add("hidden");
    }
    const messageEl = document.getElementById("update-message");
    if (data.message) {
        messageEl.textContent = data.message;
        messageEl.classList.remove("hidden");
    } else {
        messageEl.classList.add("hidden");
    }

    const body = document.getElementById("update-body");
    body.innerHTML = "";
    // With unread results above it, "Nothing new" would be wrong: the reader hasn't seen those yet (feature 6)
    if (data.nothing_new && !(Array.isArray(data.unread) && data.unread.length)) {
        const since = data.previous_check ? ` (${timeAgo(data.previous_check)})` : "";
        body.appendChild(textEl("p", `Nothing new since your last check${since}.`, "p-4 border rounded-lg bg-white"));
    }

    appendStories(body, data);

    const hidden = data.hidden_repeats || [];
    if (hidden.length) {
        const box = document.createElement("div");
        box.className = "text-sm text-gray-600";
        const n = hidden.length;
        box.appendChild(textEl("span", `${n} new ${n === 1 ? "article" : "articles"} only repeated what you'd already seen, so ${n === 1 ? "it's" : "they're"} hidden. `));
        const list = linkList(hidden);
        list.classList.add("hidden");
        const toggle = textEl("button", "Show them", "text-blue-700 hover:underline");
        toggle.onclick = () => {
            const open = list.classList.contains("hidden");
            if (open) list.classList.remove("hidden"); else list.classList.add("hidden");
            toggle.textContent = open ? "Hide them" : "Show them";
        };
        box.appendChild(toggle);
        box.appendChild(list);
        body.appendChild(box);
    }

    const unreadable = data.unreadable || [];
    if (unreadable.length) {
        const box = document.createElement("div");
        box.className = "text-sm text-gray-600";
        box.appendChild(textEl("p", "Also found, but couldn't be read (blocked or paywalled):"));
        box.appendChild(linkList(unreadable));
        body.appendChild(box);
    }

    appendNotes(body, data);
    if (data.answer_id && data.can_rate === true) {
        data.ratingTarget = data.ratingTarget || { answerId: data.answer_id };
        body.appendChild(ratingBar(data.ratingTarget));
    }
    runHooks("updateShown", data);
}

// ===================== Rating an answer (feature 2, Section J) =====================
// 👍 / 👎 under each view and under a check's update. The page sends the answer_id it already
// has (never a trace id); the server puts the rating on the trace that wrote the answer. 👎
// opens an optional comment box. Clicking again changes the rating: the server keeps one per
// answer. Saving a rating doesn't block the rest of the page (no setBusy).
const MAX_COMMENT = 1000;

// target: the answer being rated, {answerId, rating}. rating ({score, comment}) is kept on it,
// so switching tabs and back shows what was already sent.
function ratingBar(target) {
    const state = target.rating || (target.rating = { score: null, comment: "" });
    const bar = document.createElement("div");
    bar.className = "mt-3 flex flex-wrap items-center gap-2 text-sm";
    bar.setAttribute("role", "group");
    bar.setAttribute("aria-label", "Rate this answer");
    bar.appendChild(textEl("span", "Was this useful?", "text-gray-600"));

    const choice = (emoji, label, score) => {
        // The chosen one is shown (blue) as well as announced (aria-pressed)
        const b = textEl("button", emoji, "px-2 py-1 border rounded hover:bg-gray-100 disabled:opacity-50 "
            + "aria-pressed:bg-blue-100 aria-pressed:border-blue-600 aria-pressed:ring-1 aria-pressed:ring-blue-600");
        b.setAttribute("type", "button");
        b.setAttribute("aria-label", label);
        b.onclick = () => send(score, score === -1 ? state.comment : null);
        return b;
    };
    const up = choice("👍", "Useful", 1);
    const down = choice("👎", "Not useful", -1);
    bar.appendChild(up);
    bar.appendChild(down);

    // Announced by screen readers; the error is an alert, next to the buttons it belongs to
    const status = textEl("span", "", "text-green-700");
    status.setAttribute("role", "status");
    const error = textEl("span", "", "hidden text-red-700");
    error.setAttribute("role", "alert");
    bar.appendChild(status);
    bar.appendChild(error);

    // The comment box, after 👎
    const form = document.createElement("div");
    form.className = "hidden w-full flex flex-wrap items-start gap-2";
    const box = document.createElement("textarea");
    box.className = "flex-1 min-w-[16rem] border rounded p-2";
    box.setAttribute("rows", "2");
    box.setAttribute("maxlength", String(MAX_COMMENT));
    box.setAttribute("aria-label", "What was wrong? (optional)");
    box.setAttribute("placeholder", "What was wrong? (optional)");
    box.value = state.comment || "";
    const sendComment = textEl("button", "Send comment", "border border-blue-600 text-blue-700 px-3 py-1 rounded hover:bg-blue-50 disabled:opacity-50");
    sendComment.setAttribute("type", "button");
    sendComment.onclick = () => send(-1, box.value);
    form.appendChild(box);
    form.appendChild(sendComment);
    bar.appendChild(form);

    const show = () => {
        up.setAttribute("aria-pressed", state.score === 1 ? "true" : "false");
        down.setAttribute("aria-pressed", state.score === -1 ? "true" : "false");
        if (state.score === -1) form.classList.remove("hidden"); else form.classList.add("hidden");
        status.textContent = state.score === null ? "" : (state.comment ? "Thanks, your feedback and comment were saved." : "Thanks, your feedback was saved.");
    };

    let sending = false;
    async function send(score, comment) {
        if (sending) return;
        const text = (comment || "").trim();
        if (text.length > MAX_COMMENT) {
            error.textContent = `Your comment is too long. Please keep it under ${MAX_COMMENT.toLocaleString("en-US")} characters.`;
            return error.classList.remove("hidden");
        }
        sending = true;
        for (const b of [up, down, sendComment]) b.disabled = true;
        error.classList.add("hidden");
        status.textContent = "Saving...";
        const firstDown = score === -1 && state.score !== -1;
        try {
            await apiRequest("POST", "/api/feedback", { answer_id: target.answerId, score, comment: text || null });
            state.score = score;
            state.comment = text;
            show();
            // 👎 saved: offer the comment box, with the keyboard focus in it
            if (firstDown && box.focus) box.focus();
        } catch (e) {
            show();
            error.textContent = messageFor(e);
            error.classList.remove("hidden");
        } finally {
            sending = false;
            for (const b of [up, down, sendComment]) b.disabled = false;
        }
    }

    show();
    return bar;
}

// --- The story log: every story this topic has had ---
async function toggleLog() {
    const logEl = document.getElementById("story-log");
    const button = document.getElementById("log-btn");
    if (busy || !currentUpdate) return;
    if (!logEl.classList.contains("hidden")) {
        logEl.classList.add("hidden");
        button.textContent = "Story log ▸";
        return;
    }
    hideError();
    setBusy(true, "Loading the story log...");
    try {
        const data = await apiRequest("GET", `/api/follow/${encodeURIComponent(currentUpdate.watch_id)}`);
        logEl.innerHTML = "";
        const stories = data.stories || [];
        logEl.appendChild(textEl("p", `${stories.length} ${stories.length === 1 ? "story" : "stories"} since ${formatDate(data.created_at)}`, "text-gray-600"));
        for (const story of stories) {
            const card = storyCard();
            const first = (story.links || [])[0] || {};
            card.appendChild(makeLink(first.url, story.title, "font-medium text-blue-700 hover:underline"));
            const seen = formatDate(story.first_seen) === formatDate(story.last_seen)
                ? `Seen ${formatDate(story.first_seen)}`
                : `First seen ${formatDate(story.first_seen)}, last seen ${formatDate(story.last_seen)}`;
            const count = `${story.articles_seen} ${story.articles_seen === 1 ? "article" : "articles"}`;
            card.appendChild(textEl("p", [seen, (story.outlets || []).join(", "), count].filter(Boolean).join(" · "), "text-xs text-gray-500 mt-1"));
            if (story.related_to && story.related_to.title) {
                card.appendChild(textEl("p", `Related to: ${story.related_to.title}`, "text-xs text-gray-600 mt-1"));
            }
            logEl.appendChild(card);
        }
        logEl.classList.remove("hidden");
        button.textContent = "Story log ▾";
    } catch (error) {
        showError(messageFor(error), error);
    } finally {
        setBusy(false);
    }
}

// The buttons in index.html. They have no onclick="" attributes: the Content-Security-Policy refuses
// inline handlers (feature 3 #70). A button missing from the page is skipped.
function wireButtons() {
    const on = (id, handler) => { const el = document.getElementById(id); if (el) el.onclick = handler; };
    on("analyze-btn", () => fetchNews());
    for (const view of Object.keys(VIEWS)) on(`tab-${view}`, () => showView(view));
    on("follow-btn", () => followTopic());
    on("log-btn", () => toggleLog());
}

wireButtons();
renderFollowing();
openFollowLink();
