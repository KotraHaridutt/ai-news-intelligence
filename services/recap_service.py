# --- Feature 6, Section I: the weekly recap ---
# Written from the week's stored results (schedule_store.week_entries): no search, no new articles.
# Not built yet; the recap's shape is in feature-6-plan.md §2.5.


async def write(watch_id: str, week: str) -> dict | None:
    """Writes and saves the topic's recap for an ISO week ('2027-W01'), or returns the saved one. None when the
    week had nothing. Raises AppError on failure, with nothing saved, so it can be tried again."""
    raise NotImplementedError("feature 6, section I")


async def read(watch_id: str, week: str) -> dict | None:
    """The saved recap, or None. Never writes one."""
    raise NotImplementedError("feature 6, section I")
