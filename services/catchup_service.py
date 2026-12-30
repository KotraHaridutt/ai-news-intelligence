# --- Feature 6, Section H: the catch-up search ---
# On Sunday evening, searches a topic's busiest day of the week again, in two halves, for stories that didn't
# make GNews's 10 results that day. Not built yet; the contract is in feature-6-plan.md §2.3.


def wants(head: dict) -> bool:
    """Whether a topic's head (schedule_store: its daily "totals") shows a day busy enough to search again."""
    raise NotImplementedError("feature 6, section H")


async def run(watch_id: str) -> dict:
    """One check of the busiest day, saved with source "catch_up". Nothing missed is a normal result."""
    raise NotImplementedError("feature 6, section H")
