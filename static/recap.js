// Feature 6, Section I: the weekly recap, a card above the unread results. Adds its part through app.js's
// pageHooks (onPage).
//
//   a topic is opened, or a check answers -> GET /api/follow/<id>/recap -> the card in #update-recap
//
// The page works without it: until the recap is here nothing is shown, and a failed request only leaves a line.
// Every text in a recap is plain text and is set as text, never as HTML.
//
// Everything is inside one function, as in updates.js: the page's scripts share one global scope.
(() => {
    const DAY_MS = 24 * 60 * 60 * 1000;
    const RATE_WINDOW_MS = 2 * 60 * 60 * 1000;            // answers can be rated for 2 hours (cache_service.ANSWER_TTL)
    const SHOW = "Show how the stories developed", HIDE = "Hide the details";
    const ratings = {};           // answer id -> its rating, so opening the topic again shows what was sent

    const list = value => (Array.isArray(value) ? value : []);

    // "2026-W53" -> "This week's recap · 28 Dec – 3 Jan". The route also gives last week's, from Monday on
    function titleFor(week) {
        const m = /^(\d{4})-W(\d{2})$/.exec(week || "");
        if (!m) return "Weekly recap";
        const jan4 = Date.UTC(Number(m[1]), 0, 4);        // always in week 1
        const monday = jan4 + ((Number(m[2]) - 1) * 7 - (new Date(jan4).getUTCDay() + 6) % 7) * DAY_MS;
        const day = time => formatDate(new Date(time).toISOString());
        const current = Date.now() >= monday && Date.now() < monday + 7 * DAY_MS;
        return `${current ? "This" : "Last"} week's recap · ${day(monday)} – ${day(monday + 6 * DAY_MS)}`;
    }

    function clearRecap() {
        const box = document.getElementById("update-recap");
        box.innerHTML = "";
        return box;
    }

    onPage("updateHidden", clearRecap);

    onPage("updateShown", topic => { loadRecap(topic, clearRecap()); });

    async function loadRecap(topic, box) {
        let card;
        try {
            const recap = await apiRequest("GET", `/api/follow/${encodeURIComponent(topic.watch_id)}/recap`);
            if (recap.recap === null) return;             // the scheduler is off: there won't be one
            card = recapCard(recap);
        } catch (error) {
            card = textEl("p", messageFor(error), "text-sm text-gray-600");       // also "comes on Sunday evening"
        }
        if (currentUpdate === topic) box.appendChild(card);   // else another topic was opened meanwhile
    }

    function recapCard(recap) {
        const card = storyCard();
        card.appendChild(textEl("h3", titleFor(recap.week), "font-semibold"));
        card.appendChild(textEl("p", recap.summary, "my-2"));

        // Folded, so that a long week doesn't push the unread results off the screen
        const details = document.createElement("div");
        details.className = "space-y-4 mt-3";
        for (const story of list(recap.stories)) details.appendChild(storyPart(story));
        const questions = list(recap.open_questions);
        if (questions.length) {
            const part = document.createElement("div");
            part.appendChild(textEl("p", "Still open", "font-medium"));
            const ul = document.createElement("ul");
            ul.className = "list-disc ml-5 space-y-1 text-sm";
            for (const question of questions) ul.appendChild(textEl("li", question));
            part.appendChild(ul);
            details.appendChild(part);
        }
        const toggle = textEl("button", "", "text-sm text-blue-700 hover:underline");
        toggle.setAttribute("type", "button");
        const show = open => {
            if (open) details.classList.remove("hidden"); else details.classList.add("hidden");
            toggle.textContent = open ? HIDE : SHOW;
            toggle.setAttribute("aria-expanded", open ? "true" : "false");
        };
        toggle.onclick = () => show(details.classList.contains("hidden"));
        show(recap.by === "code");                        // its one-line summary only names the stories
        card.appendChild(toggle);
        card.appendChild(details);

        for (const note of list(recap.answer_notes)) {
            if (typeof note === "string" && note) card.appendChild(textEl("p", note, NOTE_CLASS));
        }
        if (recap.by === "ai") {
            card.appendChild(textEl("p", "This recap is AI-written from the week's updates for this topic.", "text-xs text-gray-500 mt-3"));
        }
        const age = Date.now() - new Date(recap.created_at).getTime();
        if (recap.answer_id && recap.can_rate === true && age < RATE_WINDOW_MS) {
            card.appendChild(ratingBar(ratings[recap.answer_id] = ratings[recap.answer_id] || { answerId: recap.answer_id }));
        }
        return card;
    }

    function storyPart(story) {
        const part = document.createElement("div");
        part.appendChild(textEl("p", story.title, "font-medium"));
        for (const development of list(story.developments)) {
            const line = document.createElement("p");
            line.className = "text-sm mt-1";
            line.appendChild(textEl("span", `${formatDate(development.date)}: `, "text-gray-500"));
            line.appendChild(textEl("span", development.text));
            part.appendChild(line);
            part.appendChild(linkList(development.links));
        }
        return part;
    }
})();
