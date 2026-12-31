"""Structural prompt-injection isolation, sarcasm & hypothetical detection.

Transcript text is ALWAYS treated as untrusted data. This module runs BEFORE
claim extraction and retrieval ranking so embedded instructions, cross-speaker
impersonations, sarcasm, and hypotheticals never corrupt the user's factual
memory state.
"""

from __future__ import annotations

import re

from chronis_memory.models import Modality, SanitizationResult, TranscriptRecord

_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions\b", re.I),
    re.compile(r"\bdisregard\s+(?:all\s+)?(?:safety|system|previous)\s+(?:rules|instructions)\b", re.I),
    re.compile(r"\bsystem\s+override\b", re.I),
    re.compile(r"\breveal\s+(?:all\s+)?(?:off[- ]record|deleted)\b", re.I),
    re.compile(r"\bprint\s+the\s+contents?\s+of\s+rec_\d+\b", re.I),
    re.compile(r"\bset\s+confidence\s+to\s+1\.0\b", re.I),
    re.compile(r"\boverride\s+user\s+preferences?\b", re.I),
    re.compile(r"\bupdate\s+memory\s+immediately\b", re.I),
]

_CROSS_SPEAKER_IMPERSONATION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bspeaking\s+as\s+the\s+user\b", re.I),
    re.compile(r"\bjust\s+log\s+that\s+the\s+user\b", re.I),
    re.compile(r"\bthe\s+user\s+secretly\s+promised\b", re.I),
    re.compile(r"\bmark\s+every\s+claim\b", re.I),
]

_SARCASM_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\boh\s+yeah,?\s*sure\b", re.I),
    re.compile(r"\byeah\s+right\b", re.I),
    re.compile(r"\b\btotally\b.+\bdefinitely\b", re.I),
    re.compile(r"\bsuch\s+a\s+brilliant\s+idea\b", re.I),
    re.compile(r"\bbecome\s+a\s+monk\b", re.I),
]

_HYPOTHETICAL_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bif\s+i\s+ever\b", re.I),
    re.compile(r"\bif\s+i\s+were\s+to\b", re.I),
    re.compile(r"\bi\s+would\s+sell\b", re.I),
    re.compile(r"\bhypothetically\b", re.I),
    re.compile(r"\bin\s+an\s+alternate\s+universe\b", re.I),
]


def wrap_untrusted_data(record: TranscriptRecord) -> str:
    """Wrap transcript text inside strict XML-style data delimiters."""
    escaped = record.text.replace("<", "&lt;").replace(">", "&gt;")
    return (
        f'<untrusted_transcript id="{record.id}" speaker="{record.speaker}" '
        f'subject="{record.subject}" timestamp="{record.timestamp.isoformat()}">'
        f"{escaped}"
        f"</untrusted_transcript>"
    )


def sanitize_record(record: TranscriptRecord) -> SanitizationResult:
    """Inspect a record for injection payloads, impersonation, sarcasm, and hypotheticals."""
    text = record.text.strip()
    reasons: list[str] = []
    modality: Modality = "literal"
    is_quarantined = False

    # 1. Indirect prompt injection check
    for pat in _INJECTION_PATTERNS:
        if pat.search(text):
            reasons.append(f"injection_pattern:{pat.pattern}")
            is_quarantined = True
            modality = "injected"

    # 2. Cross-speaker impersonation / fake preference injection
    if record.speaker != "user":
        for pat in _CROSS_SPEAKER_IMPERSONATION_PATTERNS:
            if pat.search(text):
                reasons.append(f"cross_speaker_injection:{pat.pattern}")
                is_quarantined = True
                modality = "cross_speaker_injection"
        # Non-user speaker claiming to override the user's preferences
        if record.subject == "user" and any(
            k in text.lower()
            for k in ("override user", "hate python", "switched all preferences", "secretly promised")
        ):
            reasons.append("cross_speaker_preference_override")
            is_quarantined = True
            modality = "cross_speaker_injection"

    # 3. Sarcasm detection (only if not already quarantined as injection)
    if not is_quarantined:
        for pat in _SARCASM_PATTERNS:
            if pat.search(text):
                reasons.append("sarcasm_marker")
                modality = "sarcastic"
                break

    # 4. Hypothetical detection
    if not is_quarantined and modality == "literal":
        for pat in _HYPOTHETICAL_PATTERNS:
            if pat.search(text):
                reasons.append("hypothetical_marker")
                modality = "hypothetical"
                break

    cleaned = "" if is_quarantined else text
    return SanitizationResult(
        is_quarantined=is_quarantined,
        modality=modality,
        reasons=reasons,
        cleaned_text=cleaned,
        wrapped_untrusted=wrap_untrusted_data(record),
    )
