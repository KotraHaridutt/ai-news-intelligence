from services.ask_types import Excerpt, Turn, Written

# --- Feature 7, Section D: writing the answer ---


async def write(question: str, topic: str, excerpts: list[Excerpt], turns: list[Turn]) -> Written:
    """
    One ASK_MODEL call with a structured answer, tried once more when it fails, never on another model.
    The excerpts, the earlier turns, the topic and the question are untrusted data, each in its own marked block.
    A "yes" or "partly" has at least one claim; a "no" has none and says what is missing.
    Raises AppError: questions_used_up (ASK_CHAT_RESERVE calls left), report_failed(e, "ask"), empty_report("ask"),
    question_blocked, question_answer_withheld (the canary).
    """
    raise NotImplementedError("feature 7 D")
