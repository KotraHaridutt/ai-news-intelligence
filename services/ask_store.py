from services.ask_types import Conversation, Turn

# --- Feature 7, Section F: the conversation, kept on the server ---
# Key v1:ask:<conversation id>, for CONVERSATION_TTL. It belongs to one report (its topic and built_at).


async def load(conversation_id: str | None, query: str, built_at: str) -> Conversation:
    """
    The conversation, or a new empty one: with no id, and (restarted=True) when the id is unknown, expired, malformed
    or belongs to another report. Raises cache_service.WatchStoreUnavailable when Redis can't be read.
    """
    raise NotImplementedError("feature 7 F")


async def save(conversation: Conversation, query: str, built_at: str, turn: Turn) -> str | None:
    """Adds the turn, keeps the last KEPT_TURNS, and returns the conversation's id (a new one the first time).
    None when it couldn't be saved: the answer is still shown."""
    raise NotImplementedError("feature 7 F")
