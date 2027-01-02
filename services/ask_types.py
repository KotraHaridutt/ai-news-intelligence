import os
from dataclasses import dataclass, field

from services import cache_service

# --- Questions about a report (feature 7): the shared contract ---
# What the modules pass to each other, and the numbers they share. No logic here. The order of the steps is in
# ask_service.ask:
#
#   ask_store.load  ->  ask_guard.check_question  ->  ask_search.find  ->  ask_writer.write
#                   ->  ask_guard.check_answer    ->  ask_citations.check  ->  ask_store.save
#
# The numbers were measured in Section A (implemented/features/feature-7/docs/A-measure-first.md).

MAX_QUESTION_CHARS = 300                              # after cleaning
EXCERPTS = 10                                         # the best ones, at most STORY_CAP of one story
STORY_CAP = 3
MAX_CLAIMS = 6
MAX_EXCERPTS_PER_CLAIM = 3
MARK_BELOW = 0.5                                      # Clef's P(supported by its own excerpts) under this: marked
KEPT_TURNS = 6                                        # of one conversation: the oldest go first
# A question needs its report's article list, which lives this long
CONVERSATION_TTL = cache_service.ARTICLES_TTL

# One model, no second one: Gemini 3.6 Flash's 20 daily calls are the reports', and it failed 8 of 11 tries in A
ASK_MODEL = os.getenv("GEMINI_ASK_MODEL", "gemini-3.5-flash-lite")
# This model is also the reports' backup: questions stop while it still has this many calls left today
ASK_CHAT_RESERVE = int(os.getenv("ASK_CHAT_RESERVE", "100"))

ANSWERED = ("yes", "partly", "no")


@dataclass(frozen=True)
class CheckedQuestion:
    """ask_guard.check_question: the question as it's searched, prompted, stored and shown."""
    text: str
    notice: str | None = None                         # tells the reader that personal data was taken out


@dataclass(frozen=True)
class Excerpt:
    """One chunk of an article, as the model sees it. `number` starts at 1 and is its name in the prompt."""
    number: int
    text: str
    url: str
    title: str
    outlet: str
    published_at: str
    theme_id: int = -1                                # the article's story; -1 = a story of its own
    chunk_index: int = 0


@dataclass(frozen=True)
class Turn:
    """One question and its answer. Its texts go into the next prompt as untrusted data."""
    question: str                                     # as the reader asked it
    full_question: str                                # understandable alone ("Why?" -> "Why did ...?")
    answer: str                                       # plain text
    answered: str                                     # one of ANSWERED
    at: str                                           # ISO, UTC


@dataclass
class Conversation:
    """ask_store.load. `id` is None until it was saved once."""
    id: str | None = None
    turns: list[Turn] = field(default_factory=list)   # oldest first, at most KEPT_TURNS
    # An id was given, but that conversation is gone or belongs to another report: this question stands alone
    restarted: bool = False


@dataclass(frozen=True)
class WrittenClaim:
    text: str                                         # one statement, plain text
    excerpts: tuple[int, ...]                         # Excerpt.number, best first. Not checked yet: may not exist


@dataclass(frozen=True)
class Written:
    """ask_writer.write: the model's answer, read but not checked."""
    full_question: str
    answered: str                                     # one of ANSWERED
    claims: tuple[WrittenClaim, ...] = ()             # empty when answered is "no"
    missing: str | None = None                        # what the articles don't say


@dataclass(frozen=True)
class CheckedClaim:
    text: str
    supported: bool                                   # False: shown with a clear mark
    sources: tuple[int, ...]                          # Source.number
    score: float | None = None                        # Clef's P(supported); None when it couldn't be asked


@dataclass(frozen=True)
class Source:
    """An article behind at least one claim: several excerpts of one article are one source."""
    number: int                                       # from 1, in the order the claims first use them
    url: str
    title: str
    outlet: str
    published_at: str


@dataclass(frozen=True)
class CheckedAnswer:
    """ask_citations.check."""
    claims: tuple[CheckedClaim, ...]
    sources: tuple[Source, ...]
    notes: tuple[str, ...] = ()                       # shown under the answer


@dataclass(frozen=True)
class Asked:
    """ask_service.ask: what the route needs. `shown` is the response; the rest goes into the answer's record."""
    shown: dict
    query: str                                        # the report's topic
    text: str                                         # the answer as plain text
    built_at: str
