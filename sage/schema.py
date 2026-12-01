"""Pydantic models shared by the pipeline, API, CLI and evaluation harness."""

from __future__ import annotations

import re
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

# Canonical citation forms: "BG 2.47" and "PYS 1.2".
CITATION_RE = re.compile(
    r"(?<![\w.])(?P<source>BG|PYS)\s*(?P<chapter>\d{1,2})\s*[.:]\s*(?P<verse>\d{1,3})(?!\d)",
    re.IGNORECASE,
)


class Source(str, Enum):
    GITA = "gita"
    YOGA = "yoga"


SOURCE_PREFIX: dict[Source, str] = {Source.GITA: "BG", Source.YOGA: "PYS"}


def make_reference(source: Source, chapter: int, verse: str) -> str:
    """Canonical human citation, e.g. ``BG 2.47`` / ``PYS 1.2``."""
    return f"{SOURCE_PREFIX[source]} {chapter}.{verse}"


def parse_citations(text: str) -> list[str]:
    """Return every well-formed citation in ``text``, normalised and de-duplicated.

    Accepts ``BG 2.47``, ``bg 2:47`` and ``PYS 1.2``. Preserves order.
    """
    found: list[str] = []
    for match in CITATION_RE.finditer(text or ""):
        source = Source.GITA if match["source"].upper() == "BG" else Source.YOGA
        ref = make_reference(source, int(match["chapter"]), match["verse"].lstrip("0") or "0")
        if ref not in found:
            found.append(ref)
    return found


class CorpusUnit(BaseModel):
    """One verse/sutra: the atomic unit of retrieval and citation."""

    id: str
    source: Source
    chapter: int
    verse: str
    reference: str
    sanskrit: str = ""
    translation: str
    translations: dict[str, str] = Field(default_factory=dict)
    word_meanings: str = ""
    speaker: str = ""
    concepts: list[str] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list)
    embed_text: str = ""


class RetrievedPassage(BaseModel):
    unit: CorpusUnit
    score: float
    dense_score: float | None = None
    lexical_score: float | None = None


class VersePayload(BaseModel):
    """Public representation of a source verse in an API response."""

    reference: str
    source: Source
    chapter: int
    verse: str
    speaker: str = ""
    sanskrit: str = ""
    translation: str
    word_meanings: str = ""


class TurnMetrics(BaseModel):
    """Per-response machine-checkable quality and cost metrics."""

    json_valid: bool
    schema_valid: bool
    citation_valid: bool
    citation_count: int
    citation_grounded_ratio: float
    grounded_claim_ratio: float
    length_compliant: bool
    word_count: int
    latency_ms: float
    retrieval_ms: float
    generation_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    fallback_used: bool
    repair_attempted: bool


class LLMAnswer(BaseModel):
    """The exact object the model is asked to emit."""

    answer: str
    citations: list[str] = Field(default_factory=list)
    refusal: bool = False
    refusal_reason: str | None = None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = None
    history: list["ChatMessage"] = Field(default_factory=list, max_length=24)
    top_k: int | None = Field(default=None, ge=1, le=11)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class ChatResponse(BaseModel):
    answer: str
    citations: list[str]
    verses: list[VersePayload]
    refusal: bool
    confidence: float = Field(ge=0.0, le=1.0)
    metrics: TurnMetrics
    model: str


class RetrievalHit(BaseModel):
    reference: str
    score: float
    dense_score: float | None = None
    lexical_score: float | None = None
    preview: str


class RetrieveResponse(BaseModel):
    query: str
    hits: list[RetrievalHit]
    latency_ms: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    corpus_units: int
    llm_model: str
    embed_model: str
    ollama_reachable: bool


ChatRequest.model_rebuild()
