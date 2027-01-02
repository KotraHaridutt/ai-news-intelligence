from services.ask_types import CheckedAnswer, Excerpt, Written

# --- Feature 7, Section E: every claim against its own sources ---


async def check(written: Written, excerpts: list[Excerpt]) -> CheckedAnswer:
    """
    Drops excerpt numbers that don't exist, checks each claim against only its own excerpts (Clef below MARK_BELOW,
    or a figure or date they don't contain: supported=False), and turns excerpts into numbered sources, one per
    article. A claim without a usable excerpt is kept, unsupported and without a source. Without Clef only the
    figures and dates are checked. Never raises for a failed check: an answer isn't lost because of it.
    """
    raise NotImplementedError("feature 7 E")
