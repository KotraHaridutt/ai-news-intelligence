from services.ask_types import Excerpt

# --- Feature 7, Section C: the excerpts for a question ---


async def find(question: str, previous_question: str | None, store) -> list[Excerpt]:
    """
    The best EXCERPTS excerpts of the report's index for the question, at most STORY_CAP of one story (soft),
    numbered from 1, best first. store: the report's FAISS index (rag_service.build_vector_store).
    previous_question: the last turn's full question, when there is one. Then two searches are joined by rank:
    the question alone, and the previous question followed by it (A §3). One embedding request for both.
    Raises AppError when Gemini can't embed the question.
    """
    raise NotImplementedError("feature 7 C")
