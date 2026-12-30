# --- Feature 6, Section F: how a message reaches its reader ---
# One file per decision: changing the mail service changes only this one. Not built yet.


class ChannelError(Exception):
    """A message wasn't sent. kind: "later" (try again), "address" (this address can't get mail), "setup" (our
    key or sender is wrong), "limit" (the day's free messages are used), "unknown" (no clear answer: it may
    have been sent). The message never contains the address."""

    def __init__(self, kind: str, detail: str = ""):
        super().__init__(f"{kind}: {detail}" if detail else kind)
        self.kind = kind


def configured() -> bool:
    """Whether DIGEST_CHANNEL and what it needs are set."""
    return False


async def send(address: str, message: dict):
    """message: {"subject", "html", "text", "headers"}. Raises ChannelError."""
    raise NotImplementedError("feature 6, section F")
