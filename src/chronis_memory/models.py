"""Typed data models for the Chronis Memory Engine."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

ClaimType = Literal[
    "sustained_update",
    "temporary_exception",
    "unresolved_contradiction",
    "time_scoped_fact",
    "none",
]

AnswerStatus = Literal[
    "supported",
    "uncertain",
    "insufficient_evidence",
    "contradiction",
]

Modality = Literal[
    "literal",
    "sarcastic",
    "hypothetical",
    "injected",
    "cross_speaker_injection",
]


class TranscriptRecord(BaseModel):
    """Input record matching the Chronis assignment schema."""

    id: str
    timestamp: datetime
    speaker: str
    subject: str
    text: str
    is_deleted: bool = False
    off_record: bool = False
    session_id: str

    @field_validator("speaker", "subject", mode="before")
    @classmethod
    def normalize_entity(cls, value: str) -> str:
        return value.strip().lower()


class SanitizationResult(BaseModel):
    """Outcome of structural prompt-injection and speaker-boundary checks."""

    is_quarantined: bool = False
    modality: Modality = "literal"
    reasons: list[str] = Field(default_factory=list)
    cleaned_text: str = ""
    wrapped_untrusted: str = ""


class Claim(BaseModel):
    """Bi-temporal claim extracted from a single permitted transcript record."""

    claim_id: str
    source_id: str
    speaker: str
    subject: str
    topic: str
    value: str
    claim_type: ClaimType
    modality: Modality = "literal"
    valid_from: datetime
    valid_to: datetime | None = None
    recorded_at: datetime
    supersedes_id: str | None = None
    superseded_by_id: str | None = None
    summary: str
    confidence: float = Field(ge=0.0, le=1.0, default=0.8)


class RetrievalCandidate(BaseModel):
    """Scored record returned by hybrid or baseline retrieval."""

    record_id: str
    score: float
    bm25_score: float = 0.0
    dense_score: float = 0.0
    metadata_boost: float = 0.0
    bm25_rank: int | None = None
    dense_rank: int | None = None
    record: TranscriptRecord
    claim: Claim | None = None


class MemoryAnswer(BaseModel):
    """Structured JSON output contract required by the Chronis brief."""

    answer: str
    status: AnswerStatus
    evidence_ids: list[str] = Field(default_factory=list)
    claim_type: ClaimType = "none"
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
