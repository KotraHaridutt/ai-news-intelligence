# --- Feature 6, Section C: the check engine ---
# Does one unit of the scheduler's work per call. Not built yet; the contract is in feature-6-plan.md §2.3.


async def run_next(job: str, slot: str) -> dict:
    """
    One unit of `job` in this slot ('2027-01-04-am'): {"status", "remaining", "reason", "wait"}.
      worked    one topic (or digest) done; ask again
      failed    one failed; ask again, it comes back later in the run
      waiting   nothing may start for `wait` more seconds (the pace between two checks, or another run has the lock)
      finished  this job has nothing left in this slot
      stopped   the run must end: a free limit is nearly used (`reason`)
    """
    raise NotImplementedError("feature 6, section C")
