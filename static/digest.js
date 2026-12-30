// Feature 6, Section G: the digest sign-up, and the confirm and unsubscribe pages. Adds its parts through app.js's pageHooks (onPage).
//
//   a topic is followed -> GET /api/digest/status, once -> "Send me a daily digest" under the list (#digest)
//   the form is sent -> POST /api/digest -> "Check your inbox"
//   a link in an email -> /?digest=confirm#<token> or /?digest=stop#<token> -> one button (#digest-link)
//   that button -> POST /api/digest/confirm or /api/digest/unsubscribe
//
// Opening a link changes nothing by itself: mail scanners open links too. Only the button sends the token.
// The page must work without any of this: when the status can't be read, the sign-up is left out.
//
// Everything is inside one function: the four scripts share one global scope (see updates.js).
(() => {
    const TOKEN = /^[A-Za-z0-9_-]{32,128}$/;
    const UNEXPECTED = "The server sent an unexpected response. Please try again.";
    // The server's own texts, for the two mistakes the page can see without asking it
    const BAD_ADDRESS = "That email address doesn't look right. Please check it.";
    const NO_TOPICS = "Choose at least one topic for your digest.";
    const STORED = "Your address and these topics are stored only to send this digest. They're deleted when you unsubscribe, "
        + "30 days after your last visit, or after 24 hours if you don't confirm.";

    const LINK_VIEWS = {
        confirm: {
            title: "Start your daily digest?",
            text: "You'll get an email when the automatic checks find something new in your topics. Every email has a link to stop it.",
            button: "Start the digest", working: "Starting...", endpoint: "/api/digest/confirm", done: confirmed,
        },
        stop: {
            title: "Stop your daily digest?",
            text: "You won't get any more emails, and your address is deleted. The topics you follow on this page stay.",
            button: "Stop the digest", working: "Stopping...", endpoint: "/api/digest/unsubscribe", done: stopped,
        },
    };

    const BUTTON = "bg-blue-600 text-white px-3 py-1 rounded hover:bg-blue-700 disabled:opacity-50 disabled:cursor-not-allowed";
    const LINK_BUTTON = "text-blue-700 hover:underline";

    function make(tag, className, attributes) {
        const el = document.createElement(tag);
        if (className) el.className = className;
        for (const [name, value] of Object.entries(attributes || {})) el.setAttribute(name, value);
        return el;
    }

    function makeButton(label, className, onClick) {
        const button = textEl("button", label, className);
        button.setAttribute("type", "button");
        button.onclick = onClick;
        return button;
    }

    const show = (el, on) => { if (on) el.classList.remove("hidden"); else el.classList.add("hidden"); };

    // A heading that takes the keyboard focus when it replaces the button that was just used
    function focusTitle(text) {
        const title = textEl("h3", text, "font-semibold");
        title.setAttribute("tabindex", "-1");
        return title;
    }

    // A button that is disabled while its request runs loses the focus. After a failure it gets it back,
    // unless the reader has moved on
    function giveFocusBack(button) {
        if (document.activeElement === document.body) button.focus();
    }

    // ===================== The sign-up =====================

    let statusAsked = false;
    let enabled = false;        // stays false when the digest isn't set up, or the server couldn't say
    let signUp = null;          // the parts of the form, built once: drawing it again would empty it
    const rows = new Map();     // watch id -> {row, box, label, wanted}, one checkbox per topic

    // Runs at every draw of the list, so it may ask only once: that's why there is no loop here.
    function followingChanged(list) {
        if (list.length && !statusAsked) {
            statusAsked = true;
            askStatus();
        }
        drawSignUp();
    }

    async function askStatus() {
        try {
            enabled = (await apiRequest("GET", "/api/digest/status")).enabled === true;
        } catch (error) {
            console.error("The digest's status couldn't be read:", error);
        }
        drawSignUp();
    }

    function drawSignUp() {
        const usable = enabled && followed.some(entry => !entry.expired);
        if (usable && !signUp) signUp = buildSignUp();
        if (signUp) syncTopics();
        show(document.getElementById("digest"), usable);
    }

    function buildSignUp() {
        const opener = makeButton("Send me a daily digest", `${LINK_BUTTON} text-sm font-medium`, () => {
            const opening = form.classList.contains("hidden");
            show(form, opening);
            opener.setAttribute("aria-expanded", opening ? "true" : "false");
            if (opening) address.focus();
        });
        opener.setAttribute("aria-expanded", "false");
        opener.setAttribute("aria-controls", "digest-form");

        // novalidate: the browser's own bubble would replace our messages, in another wording
        const form = make("form", "hidden mt-3 space-y-3 text-sm", { id: "digest-form", novalidate: "" });
        form.appendChild(textEl("p", "An email after the automatic checks, only when they found something new. "
            + "On Sunday evening it starts with the weekly recap.", "text-gray-600"));

        const line = make("div", "flex flex-wrap items-center gap-2");
        const label = textEl("label", "Email address", "font-medium");
        label.setAttribute("for", "digest-address");
        const address = make("input", "flex-1 min-w-[16rem] border rounded p-2", {
            id: "digest-address", type: "email", autocomplete: "email", maxlength: "254",
            "aria-describedby": "digest-stored digest-error",
        });
        line.appendChild(label);
        line.appendChild(address);
        form.appendChild(line);

        const topics = make("fieldset", "space-y-1");
        topics.appendChild(textEl("legend", "Topics", "font-medium mb-1"));
        form.appendChild(topics);

        const stored = textEl("p", STORED, "text-xs text-gray-500");
        stored.setAttribute("id", "digest-stored");
        form.appendChild(stored);

        const submit = textEl("button", "Send confirmation email", BUTTON);
        submit.setAttribute("type", "submit");
        form.appendChild(submit);
        const progress = make("p", "text-gray-600", { role: "status" });
        form.appendChild(progress);
        const error = make("p", "hidden text-red-700", { id: "digest-error", role: "alert" });
        form.appendChild(error);

        const sent = make("div", "hidden space-y-1 text-sm");
        const parts = { opener, form, address, topics, submit, progress, error, sent, sending: false };
        // Enter in the address field sends the form too. The page itself never leaves: script sends it
        form.onsubmit = event => { event.preventDefault(); sendSignUp(parts); };

        const box = document.getElementById("digest");
        for (const el of [opener, form, sent]) box.appendChild(el);
        return parts;
    }

    // Brings the checkboxes in line with the list. The ones that stay aren't touched, so a choice, and the
    // keyboard focus on it, survive the list being drawn again (every check and every badge does that)
    function syncTopics() {
        for (const [id, topic] of rows) {
            if (followedEntry(id)) continue;
            signUp.topics.removeChild(topic.row);
            rows.delete(id);
        }
        for (const entry of followed) {
            let topic = rows.get(entry.watch_id);
            if (!topic) {
                topic = { row: make("label", "flex items-center gap-2"), box: make("input", "", { type: "checkbox" }),
                          label: textEl("span", ""), wanted: true };
                const { box } = topic;
                box.onchange = () => { rows.get(entry.watch_id).wanted = box.checked; };
                topic.row.appendChild(box);
                topic.row.appendChild(topic.label);
                signUp.topics.appendChild(topic.row);
                rows.set(entry.watch_id, topic);
            }
            // An expired topic can't be chosen. If it turns out to be alive, the reader's choice is back
            const expired = Boolean(entry.expired);
            const text = expired ? `${entry.query} (expired)` : entry.query;
            if (topic.label.textContent !== text) topic.label.textContent = text;
            topic.label.className = expired ? "text-gray-500" : "";
            topic.box.disabled = expired;
            topic.box.checked = !expired && topic.wanted;
        }
    }

    function signUpError(text, field) {
        signUp.error.textContent = text;
        show(signUp.error, true);
        if (field) field.focus();
    }

    async function sendSignUp(parts) {
        if (parts.sending) return;
        show(parts.error, false);
        parts.error.textContent = "";
        parts.address.setAttribute("aria-invalid", "false");
        const address = parts.address.value.trim();
        const chosen = [...rows].filter(([, topic]) => topic.box.checked).map(([id]) => id);
        // Only what is certainly wrong. Whether an address is valid is the server's decision
        if (!address.includes("@")) {
            parts.address.setAttribute("aria-invalid", "true");
            return signUpError(BAD_ADDRESS, parts.address);
        }
        if (!chosen.length) {
            const first = [...rows.values()].find(topic => !topic.box.disabled);
            return signUpError(NO_TOPICS, first && first.box);
        }

        parts.sending = true;
        parts.submit.disabled = true;
        parts.progress.textContent = "Sending the confirmation email...";
        try {
            const data = await apiRequest("POST", "/api/digest", { address, watch_ids: chosen });
            if (data.status !== "confirm_sent") throw new ShownError(UNEXPECTED);
            showSent(parts, address);
        } catch (error) {
            signUpError(messageFor(error));
        } finally {
            parts.sending = false;
            parts.submit.disabled = false;
            parts.progress.textContent = "";
            giveFocusBack(parts.submit);          // after a success the focus is on "Check your inbox" already
        }
    }

    // The same words for a new and a known address, as in the server's answer: the page can't tell either
    function showSent(parts, address) {
        parts.sent.innerHTML = "";
        const title = focusTitle("Check your inbox");
        parts.sent.appendChild(title);
        // The address is shown because a typing mistake in it is the likeliest reason for no email
        parts.sent.appendChild(textEl("p", `We've sent a link to ${address}. Open it within 24 hours to start your digest.`, "break-words"));
        parts.sent.appendChild(textEl("p", "Until then, no digest is sent. If the email isn't there, look in your spam folder.", "text-gray-600"));
        parts.sent.appendChild(makeButton("Change the address or topics", LINK_BUTTON, () => {
            show(parts.sent, false);
            show(parts.opener, true);
            show(parts.form, true);
            parts.address.focus();
        }));
        show(parts.form, false);
        show(parts.opener, false);
        show(parts.sent, true);
        title.focus();
    }

    // ===================== The links in the emails =====================

    function openDigestLink() {
        let kind = null, token = "";
        try {
            kind = new URLSearchParams(location.search).get("digest");
            if (kind === null) return;
            token = String(location.hash || "").slice(1);
            // Out of the address bar and the history first, before anything here is drawn or sent
            history.replaceState(null, "", location.pathname);
        } catch (error) {
            if (kind === null) return;            // a browser that refuses replaceState can still use the link
        }
        const view = Object.prototype.hasOwnProperty.call(LINK_VIEWS, kind) ? LINK_VIEWS[kind] : null;
        if (view && TOKEN.test(token)) drawLink(view, token);
        else drawLinkSection("This link is incomplete", ["Open it again from the email, or copy the whole link."]);
    }

    // Empties the section and fills it: a title, then lines of text
    function drawLinkSection(title, lines) {
        const section = document.getElementById("digest-link");
        section.innerHTML = "";
        const heading = focusTitle(title);
        section.appendChild(heading);
        for (const line of lines) section.appendChild(textEl("p", line, "mt-1 text-sm break-words"));
        show(section, true);
        return { section, heading };
    }

    // The token lives only in this function: never in the page, the storage or a log
    function drawLink(view, token) {
        const { section, heading } = drawLinkSection(view.title, [view.text]);
        const button = makeButton(view.button, `${BUTTON} mt-3`, async () => {
            if (button.disabled) return;
            button.disabled = true;
            button.textContent = view.working;
            show(error, false);
            error.textContent = "";
            try {
                view.done(await apiRequest("POST", view.endpoint, { token }));
            } catch (failure) {
                error.textContent = messageFor(failure);
                show(error, true);
                if (failure instanceof ShownError && failure.status === 410) {
                    section.removeChild(button);          // expired: trying again can't help
                    heading.focus();
                    return;
                }
                button.disabled = false;
                button.textContent = view.button;
                giveFocusBack(button);
            }
        });
        section.appendChild(button);
        const error = make("p", "hidden mt-3 text-sm text-red-700", { role: "alert" });
        section.appendChild(error);
    }

    function confirmed(data) {
        if (data.status !== "on") throw new ShownError(UNEXPECTED);
        const topics = (Array.isArray(data.topics) ? data.topics : []).filter(t => typeof t === "string" && t);
        const lines = ["You'll get an email when the automatic checks find something new."];
        if (topics.length) lines.unshift(`Topics: ${topics.join(", ")}`);
        drawLinkSection(data.already === true ? "Your daily digest is already on" : "Your daily digest is on", lines).heading.focus();
    }

    function stopped(data) {
        if (data.status !== "off") throw new ShownError(UNEXPECTED);
        const text = typeof data.message === "string" && data.message ? data.message : "You're unsubscribed.";
        drawLinkSection("Your daily digest is off", [text]).heading.focus();
    }

    // ===================== Start =====================

    openDigestLink();
    onPage("followingShown", followingChanged);
    followingChanged(followed);          // app.js drew the list before this file was loaded
})();
