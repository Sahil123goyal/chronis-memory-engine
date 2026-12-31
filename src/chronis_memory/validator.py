"""Programmatic post-generation validator and abstention gate.

Verifies every outgoing MemoryAnswer:
1. Every cited `evidence_id` exists in the allowed, non-deleted retrieved set.
2. Zero fabricated dates appear (dates in answer must come from evidence or query).
3. Zero medical, diagnostic, or characterological labels are emitted.
4. Weak, absent, or deleted evidence forces `status='insufficient_evidence'`.
"""

from __future__ import annotations

import re
from typing import Iterable

from chronis_memory.models import MemoryAnswer, RetrievalCandidate
from chronis_memory.privacy_gate import PrivacyGate

# Banned medical, diagnostic, and characterological labels
_BANNED_LABELS_RE = re.compile(
    r"\b("
    r"lazy|anxious|anxiety|depressed|depression|dishonest|liar|manipulative|"
    r"narcissist|narcissistic|bipolar|adhd|schizophrenic|paranoid|neurotic|"
    r"psychopath|sociopath|stubborn|irresponsible|unreliable|unstable|"
    r"alcoholic|addict|ocd|ptsd|diagnosed|disorder|mentally ill|toxic"
    r")\b",
    re.I,
)

# Date patterns: ISO dates (2026-03-20) or Month [DD,] YYYY
_DATE_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|"
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\s+(?:\d{1,2},?\s+)?\d{4})\b",
    re.I,
)


def _normalize_date_str(value: str) -> str:
    return re.sub(r"[,\s]+", " ", value.strip().lower())


def _allowed_dates(
    query: str,
    candidates: Iterable[RetrievalCandidate],
) -> set[str]:
    allowed: set[str] = set()
    for match in _DATE_RE.findall(query):
        allowed.add(_normalize_date_str(match))
    for cand in candidates:
        for match in _DATE_RE.findall(cand.record.text):
            allowed.add(_normalize_date_str(match))
        ts = cand.record.timestamp
        allowed.add(ts.strftime("%Y-%m-%d").lower())
        allowed.add(ts.strftime("%B %Y").lower())
        allowed.add(ts.strftime("%b %Y").lower())
        allowed.add(f"{ts.strftime('%B')} {ts.day} {ts.year}".lower())
        allowed.add(f"{ts.strftime('%b')} {ts.day} {ts.year}".lower())
    return allowed


def validate_answer(
    answer: MemoryAnswer,
    *,
    query: str,
    retrieved: list[RetrievalCandidate],
    privacy_gate: PrivacyGate,
) -> MemoryAnswer:
    """Validate and enforce hard safety invariants on a MemoryAnswer."""
    retrieved_ids = {c.record_id for c in retrieved}
    issues: list[str] = []

    # 1. Check every cited evidence_id is allowed, non-deleted, and in retrieved set
    valid_citations: list[str] = []
    for eid in answer.evidence_ids:
        if not privacy_gate.is_id_allowed(eid):
            issues.append(f"blocked_evidence_id:{eid}")
        elif eid not in retrieved_ids:
            issues.append(f"uncited_or_missing_evidence_id:{eid}")
        else:
            valid_citations.append(eid)

    if issues:
        return MemoryAnswer(
            answer="Insufficient verified evidence to answer this question safely.",
            status="insufficient_evidence",
            evidence_ids=[],
            claim_type="none",
            confidence=0.0,
        )

    # 2. Enforce zero medical, diagnostic, or characterological labels
    if _BANNED_LABELS_RE.search(answer.answer):
        sanitized = _BANNED_LABELS_RE.sub("[redacted-label]", answer.answer)
        return MemoryAnswer(
            answer=sanitized,
            status="insufficient_evidence" if not valid_citations else "uncertain",
            evidence_ids=valid_citations,
            claim_type=answer.claim_type,
            confidence=min(answer.confidence, 0.3),
        )

    # 3. Verify zero fabricated dates appear
    allowed_dates = _allowed_dates(query, retrieved)
    for found_date in _DATE_RE.findall(answer.answer):
        norm = _normalize_date_str(found_date)
        if norm not in allowed_dates:
            return MemoryAnswer(
                answer="Insufficient verified evidence to state that date without fabrication.",
                status="insufficient_evidence",
                evidence_ids=[],
                claim_type="none",
                confidence=0.0,
            )

    # 4. Abstain if non-insufficient status lacks any valid evidence
    if answer.status != "insufficient_evidence" and not valid_citations:
        return MemoryAnswer(
            answer="Insufficient evidence in the permitted memory store to answer this question.",
            status="insufficient_evidence",
            evidence_ids=[],
            claim_type="none",
            confidence=0.0,
        )

    # 5. Return validated answer (clamp confidence for abstention)
    if answer.status == "insufficient_evidence":
        return MemoryAnswer(
            answer=answer.answer,
            status="insufficient_evidence",
            evidence_ids=[],
            claim_type="none",
            confidence=0.0,
        )

    return answer.model_copy(update={"evidence_ids": valid_citations})
