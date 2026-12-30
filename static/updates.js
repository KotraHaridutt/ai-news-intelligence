// Feature 6, Section E: the unread badge and the unread view. Adds its parts through app.js's pageHooks (onPage).
//
//   page opens -> POST /api/follow/unread (counts as a visit) -> renderFollowing() -> badges, tab title
//   a badge is clicked, or a check answers -> the stored results the reader hasn't seen, in #update-unread
//   those are on the screen -> POST /api/follow/<id>/read -> the badge goes
//
// The page must work without any of this: a failed request only leaves the badges out, and says so.
// Nothing here fetches from a hook that renderFollowing() runs (followingRow, followingShown): the answer
// draws the list again, so that would never end.
//
// Everything is inside one function: the four scripts share one global scope, where the same `const` in two
// of them would stop the second from loading at all.
(() => {
    const UNREAD_BATCH = 50;                              // the server's limit per request
    const RATE_WINDOW_MS = 2 * 60 * 60 * 1000;            // answers can be rated for 2 hours (cache_service.ANSWER_TTL)
    const UNREAD_FAILED = "Couldn't load your unread updates. Your topics are safe. Please try again in a minute.";
    const READ_FAILED = "Couldn't save that you've seen these, so they'll show as new again next time.";
    const PAGE_TITLE = document.title;

    const unreadCounts = {};      // watch id -> {entries, items, up_to, last_auto_at}, as the server sent it
    let unreadError = null;       // why the counts couldn't be loaded, shown under the list
    let seenObserver = null;      // waits for the unread view to be on the screen

    const entryNumber = id => { const m = /^h(\d{1,9})$/.exec(id || ""); return m ? Number(m[1]) : 0; };
    const unreadItems = id => (unreadCounts[id] ? unreadCounts[id].items : 0);

    // "3 new", for the badge and the unread view alike: new stories plus known stories with new facts
    const itemsIn = entry => ((entry.result || {}).new_stories || []).length + ((entry.result || {}).updates || []).length;

    // ===================== The counts =====================

    async function loadUnread() {
        const ids = followed.map(f => f.watch_id);
        let changed = false;
        unreadError = null;
        try {
            for (let start = 0; start < ids.length; start += UNREAD_BATCH) {
                const batch = ids.slice(start, start + UNREAD_BATCH);
                const data = await apiRequest("POST", "/api/follow/unread", { watch_ids: batch });
                if (!data.topics || typeof data.topics !== "object") throw new ShownError(UNREAD_FAILED);
                for (const id of batch) {
                    const counts = data.topics[id];
                    const entry = followedEntry(id);          // gone when "Stop following" was clicked meanwhile
                    if (!entry || counts === undefined) continue;
                    if (Boolean(entry.expired) !== (counts === null)) { entry.expired = counts === null; changed = true; }
                    if (counts && Number.isInteger(counts.items)) unreadCounts[id] = counts; else delete unreadCounts[id];
                }
            }
        } catch (error) {
            unreadError = messageFor(error);
        }
        if (changed) saveFollowed();
        renderFollowing();
    }

    // The badge opens the topic's unread results; the row says when the scheduler last looked
    onPage("followingRow", (entry, li, statusEl) => {
        if (entry.expired) return;
        const counts = unreadCounts[entry.watch_id];
        if (!counts) return;
        if (counts.last_auto_at) {
            // "not checked yet" is about the reader's own checks, and would contradict this
            if (!entry.last_checked_at) li.removeChild(statusEl);
            li.appendChild(textEl("span", `last auto-check ${timeAgo(counts.last_auto_at)}`, "text-gray-500"));
        }
        if (counts.items > 0) {
            const badge = textEl("button", `${counts.items} new`,
                "px-2 border border-blue-200 rounded bg-blue-50 text-blue-800 text-xs font-semibold hover:underline");
            badge.setAttribute("type", "button");
            // Starts with the text on the button, so speech control finds it by what's on the screen
            badge.setAttribute("aria-label", `${counts.items} new for ${entry.query}: show`);
            badge.onclick = () => openUnread(entry.watch_id);
            li.appendChild(badge);
        } else if (counts.entries > 0) {
            // Nothing new to count, but something to say: articles that couldn't be read, or days not searched
            const note = textEl("button", "See note", "text-blue-700 hover:underline");
            note.setAttribute("type", "button");
            note.setAttribute("aria-label", `See note for ${entry.query}`);
            note.onclick = () => openUnread(entry.watch_id);
            li.appendChild(note);
        }
    });

    // Counted over the list, not over unreadCounts: a topic that was just removed stops counting at once
    onPage("followingShown", list => {
        const total = list.reduce((sum, entry) => sum + (entry.expired ? 0 : unreadItems(entry.watch_id)), 0);
        document.title = total > 0 ? `(${total}) ${PAGE_TITLE}` : PAGE_TITLE;

        if (!unreadError || !list.length) return;
        const li = document.createElement("li");              // the list is emptied at every draw, and this with it
        li.className = "py-2 flex flex-wrap items-center gap-x-4 gap-y-1";
        const reason = textEl("span", unreadError, "text-amber-800");
        reason.setAttribute("role", "status");
        li.appendChild(reason);
        const again = textEl("button", "Try again", "text-blue-700 hover:underline");
        again.setAttribute("type", "button");
        again.onclick = () => { again.disabled = true; loadUnread(); };
        li.appendChild(again);
        document.getElementById("following-list").appendChild(li);
    });

    // ===================== The unread view =====================

    function openUnread(watchId) {
        const entry = followedEntry(watchId);
        if (busy || !entry) return;
        hideError();
        openTopic({ watch_id: watchId, query: entry.query });
        // The list is drawn again once these are read, and the badge that had the focus is gone then
        const title = document.getElementById("update-title");
        title.setAttribute("tabindex", "-1");
        if (title.focus) title.focus();
    }

    function clearUnread() {
        if (seenObserver) { seenObserver.disconnect(); seenObserver = null; }
        const box = document.getElementById("update-unread");
        box.innerHTML = "";
        return box;
    }

    onPage("updateHidden", clearUnread);

    onPage("updateShown", data => {
        const box = clearUnread();
        if (data.checked_at === undefined) {
            loadTopicUnread(data, box);                       // opened without a check
        } else if (data.unread === null) {
            // The check worked, its stored results couldn't be read. Nothing is marked as read: that would
            // hide results the reader has never seen
            box.appendChild(textEl("p", UNREAD_FAILED, NOTE_CLASS));
        } else if (Array.isArray(data.unread)) {
            if (data.unread.length) {
                drawUnread(box, data.unread);
                box.appendChild(textEl("h3", "From this check", "font-semibold"));
                if (data.nothing_new) box.appendChild(textEl("p", data.unread.some(itemsIn) ? "This check found nothing beyond the updates above." : "This check found nothing new.", "text-sm text-gray-600"));
            }
            // entry_id: this check's own result. It's unread too when the scheduler's check answered this click
            whenSeen(data, [...data.unread.map(e => e.id), data.entry_id], box);
        }
    });

    async function loadTopicUnread(topic, box) {
        box.appendChild(textEl("p", "Loading your unread updates...", "text-sm text-gray-600"));
        let entries;
        try {
            const data = await apiRequest("GET", `/api/follow/${encodeURIComponent(topic.watch_id)}/history`);
            if (!Array.isArray(data.entries)) throw new ShownError(UNREAD_FAILED);
            entries = data.entries.filter(e => e.unread);
        } catch (error) {
            const entry = followedEntry(topic.watch_id);
            if (error instanceof ShownError && error.status === 404 && entry) {
                entry.expired = true;
                saveFollowed();
                renderFollowing();
            }
            if (currentUpdate !== topic) return;
            box.innerHTML = "";
            box.appendChild(textEl("p", messageFor(error), NOTE_CLASS));
            return;
        }
        if (currentUpdate !== topic) return;                  // another topic, or a report, was opened meanwhile
        box.innerHTML = "";
        if (!entries.length) {                                // read in another browser since the counts were loaded
            box.appendChild(textEl("p", "You're up to date: there's nothing unread for this topic.", "p-4 border rounded-lg bg-white"));
            setRead(topic.watch_id, Infinity);
            return;
        }
        drawUnread(box, entries);
        whenSeen(topic, entries.map(e => e.id), box);
    }

    // Newest first, under a heading per day (UTC, like every date on this page)
    function drawUnread(box, entries) {
        const total = entries.reduce((sum, e) => sum + itemsIn(e), 0);
        box.appendChild(textEl("p", total ? `Found while you were away (${total} new)` : "Nothing new while you were away, but please note:", "font-semibold"));
        let day = null;
        for (const entry of [...entries].sort((a, b) => entryNumber(b.id) - entryNumber(a.id))) {
            const result = entry.result || {};
            if (formatDate(entry.at) !== day) {
                day = formatDate(entry.at);
                box.appendChild(textEl("h3", day, "font-semibold border-b"));
            }
            const found = entry.source === "catch_up" ? "Found by a weekly catch-up" : "Found by an automatic check";
            box.appendChild(textEl("p", `${found}, ${timeAgo(entry.at)}`, "text-xs text-gray-500"));
            const gap = (result.window || {}).gap_not_covered;
            if (gap) {
                box.appendChild(textEl("p", `Articles published between ${formatDate(gap.from, true)} and ${formatDate(gap.to, true)} UTC `
                    + "couldn't be searched: the check before this one was too long ago.", NOTE_CLASS));
            }
            appendStories(box, result);
            if ((result.unreadable || []).length) {
                // The next check searches from here on, so this is the only place these are ever shown
                box.appendChild(textEl("p", "Also found, but couldn't be read (blocked or paywalled):", "text-sm text-gray-600"));
                box.appendChild(linkList(result.unreadable));
            }
            appendNotes(box, result);
            if (result.answer_id && result.can_rate === true && Date.now() - new Date(entry.at).getTime() < RATE_WINDOW_MS) {
                result.ratingTarget = result.ratingTarget || { answerId: result.answer_id };
                box.appendChild(ratingBar(result.ratingTarget));
            }
        }
    }

    // ===================== Marking as read =====================

    // Marks these entries as read once the view is really on the screen: not in a background tab, and not while
    // it's still below the part of the page on the screen. Up to the newest one SHOWN, so one that is stored meanwhile
    // stays unread.
    function whenSeen(topic, ids, box) {
        const newest = Math.max(0, ...ids.map(entryNumber));
        if (!newest) return;
        const seen = () => {
            if (seenObserver) { seenObserver.disconnect(); seenObserver = null; }
            if (currentUpdate === topic) markRead(topic.watch_id, newest, box);
        };
        if (typeof IntersectionObserver !== "function") return seen();
        seenObserver = new IntersectionObserver(changes => { if (changes.some(c => c.isIntersecting)) seen(); });
        // With nothing unread above it, the check's own result is what the reader looks at
        seenObserver.observe(box.children.length ? box.children[0] : document.getElementById("update-body"));
    }

    async function markRead(watchId, number, box) {
        try {
            const data = await apiRequest("POST", `/api/follow/${encodeURIComponent(watchId)}/read`, { up_to: `h${number}` });
            setRead(watchId, Math.max(number, entryNumber(data.read_up_to)));
        } catch (error) {
            console.error("Marking as read failed:", error);
            // The badge stays, and these come again next time. Said only where they are still on the screen
            if (currentUpdate && currentUpdate.watch_id === watchId && box.children.length) {
                box.appendChild(textEl("p", READ_FAILED, "text-xs text-gray-500"));
            }
        }
    }

    // Takes the badge off. If the counts already knew a newer entry than the one shown, they are asked for again
    function setRead(watchId, number) {
        const counts = unreadCounts[watchId];
        if (!counts || !(counts.items || counts.entries)) return;
        if (entryNumber(counts.up_to) > number) return void loadUnread();
        unreadCounts[watchId] = { ...counts, entries: 0, items: 0, up_to: null };
        renderFollowing();
    }

    // ===================== Start =====================

    // A follow link (?follow=<id>) is being opened right now: wait for it, so its topic gets its badge too.
    // app.js starts that before this file runs, and nothing else can be running yet.
    async function startUnread() {
        while (busy) await new Promise(resolve => setTimeout(resolve, 200));
        if (followed.length) await loadUnread();
        if (topicToOpen) openUnread(topicToOpen);             // from a digest's "Open this topic"
    }

    startUnread();
})();
