from services.ask_types import CheckedAnswer, Excerpt, Written

# --- Feature 7, Section H: free code checks on every live answer ---


def record(written: Written, checked: CheckedAnswer, excerpts: list[Excerpt]) -> dict:
    """The checks' scores ({name: 0..1}), sent as feedback on the request's trace like services/online_checks.py.
    Never raises. {} until Section H builds it."""
    return {}
