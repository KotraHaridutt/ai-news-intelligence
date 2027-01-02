from services.ask_types import CheckedQuestion, Excerpt, Written

# --- Feature 7, Section F: question and answer safety ---


async def check_question(raw: str | None) -> CheckedQuestion:
    """
    The question cleaned (hidden characters, spaces; "?" stays) and checked: empty, too long, personal data, intent,
    scrambled text. The modes are the topic checks' own (SAFETY_INTENT, SAFETY_PII, ...).
    Raises AppError: question_empty, question_too_long, question_only_personal_data, question_refused.
    """
    raise NotImplementedError("feature 7 F")


async def check_answer(written: Written, excerpts: list[Excerpt]) -> Written:
    """
    The model's texts (claims, missing, full_question) after the app's checks: contact details the excerpts don't
    contain are masked. Raises question_answer_withheld for hateful wording of the model's own (enforce mode).
    """
    raise NotImplementedError("feature 7 F")
