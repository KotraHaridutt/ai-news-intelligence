# --- Feature 6, Section F: the daily digest, server side ---
# Not built yet; the contract is in feature-6-plan.md §2.3. An address never appears in a log, trace or error.


async def send_next(slot: str) -> dict:
    """Sends the next subscriber's digest for this slot: {"status", "remaining", "reason"}, as run_next's."""
    raise NotImplementedError("feature 6, section F")
