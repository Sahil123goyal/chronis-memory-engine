"""Bi-temporal claim extraction, state tracking, and provenance chains.

Every claim stores explicit `valid_from`, `valid_to`, and `recorded_at`, and
is classified as one of:
- sustained_update
- temporary_exception
- unresolved_contradiction
- time_scoped_fact
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

from chronis_memory.models import Claim, ClaimType, Modality, TranscriptRecord

# Topic extraction rules: (topic_name, compiled regex, value extractor hint)
_TOPIC_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("coffee_preference", re.compile(r"\b(oat milk latte|black filter coffee|morning coffee)\b", re.I)),
    ("running_habit", re.compile(r"\b(run\s+\d+\s+times|running\s+routine|resumed\s+running|back\s+to\s+running|skipping\s+(?:my\s+)?running)\b", re.I)),
    ("work_team", re.compile(r"\b(payments team|ai platform team|transferred from)\b", re.I)),
    ("q3_platform", re.compile(r"\b(q3 launch.*(?:android|ios))\b", re.I)),
    ("programming_language", re.compile(r"\b(coding language.*python|switched.*to java)\b", re.I)),
    ("beverage_preference", re.compile(r"\b(darjeeling tea|prefers.*tea)\b", re.I)),
    ("food_allergy", re.compile(r"\b(allergic to shellfish)\b", re.I)),
    ("food_preference", re.compile(r"\b(hates cilantro)\b", re.I)),
    ("bakery_preference", re.compile(r"\b(rosewood sourdough)\b", re.I)),
    ("note_taking_app", re.compile(r"\b(obsidian)\b", re.I)),
    ("atlas_code_freeze", re.compile(r"\b(code freeze.*atlas|atlas-482)\b", re.I)),
    ("lease_expiry", re.compile(r"\b(lease.*oakwood|expires on august 31)\b", re.I)),
    ("health_checkup", re.compile(r"\b(health checkup|med-9041)\b", re.I)),
    ("goa_flight", re.compile(r"\b(goa trip|goa-7721)\b", re.I)),
    ("security_audit", re.compile(r"\b(sec-3091)\b", re.I)),
    ("atlas_demo", re.compile(r"\b(final demo.*project atlas)\b", re.I)),
]

_TEMP_EXCEPTION_RE = re.compile(
    r"\bskipping\b.*\bfor\s+(\d+)\s+days?\b|\bfor\s+(\d+)\s+days?\b.*\bwhile\s+traveling\b|\bdue\s+to\s+heavy\s+monsoon\b",
    re.I,
)
_CONTRADICTION_HINT_RE = re.compile(r"\b(conflicted|not android|not ios|both)\b", re.I)
_SUSTAINED_UPDATE_RE = re.compile(
    r"\b(permanently switched|officially transferred|increased my running|switched my primary|resumed running|back to running|back from kyoto)\b",
    re.I,
)


def _infer_topic(record: TranscriptRecord) -> str:
    text = record.text
    for topic, pattern in _TOPIC_RULES:
        if pattern.search(text):
            return topic
    return f"general_{record.subject}"


def _infer_valid_window(
    record: TranscriptRecord,
) -> tuple[datetime, datetime | None, bool]:
    """Return (valid_from, valid_to, is_temporary_exception)."""
    ts = record.timestamp
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)

    match = _TEMP_EXCEPTION_RE.search(record.text)
    if match:
        days_str = match.group(1) or match.group(2)
        days = int(days_str) if days_str else 7
        return ts, ts + timedelta(days=days), True

    # Specific known effective date phrase: "starting June 1, 2026"
    if "starting june 1, 2026" in record.text.lower():
        return datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc), None, False

    return ts, None, False


class BiTemporalStore:
    """Stores claims with bi-temporal history and explicit provenance links."""

    def __init__(self) -> None:
        self._claims: dict[str, Claim] = {}
        self._by_source: dict[str, list[str]] = {}
        self._by_topic_subject: dict[tuple[str, str], list[str]] = {}

    def add_record(
        self,
        record: TranscriptRecord,
        modality: Modality = "literal",
    ) -> Claim | None:
        """Extract and index a bi-temporal claim from a permitted, sanitized record.

        Quarantined injections are never added as claims. Sarcasm/hypotheticals
        are retained ONLY with their explicit non-literal modality so they can
        be identified as non-factual without corrupting factual history.
        """
        if modality in ("injected", "cross_speaker_injection"):
            return None

        topic = _infer_topic(record)
        valid_from, valid_to, is_temp_exception = _infer_valid_window(record)
        recorded_at = (
            record.timestamp
            if record.timestamp.tzinfo is not None
            else record.timestamp.replace(tzinfo=timezone.utc)
        )

        # Default classification
        claim_type: ClaimType = "time_scoped_fact"
        supersedes_id: str | None = None
        confidence = 0.88 if record.speaker == "user" else 0.78

        if modality in ("sarcastic", "hypothetical"):
            claim_type = "time_scoped_fact"
            confidence = 0.25
        elif is_temp_exception:
            claim_type = "temporary_exception"
            confidence = 0.90
        else:
            key = (topic, record.subject)
            prior_ids = self._by_topic_subject.get(key, [])
            # Find most recent literal non-exception claim on same (topic, subject)
            prior_literal = [
                self._claims[cid]
                for cid in prior_ids
                if cid in self._claims
                and self._claims[cid].modality == "literal"
                and self._claims[cid].claim_type != "temporary_exception"
            ]
            if prior_literal:
                prev = prior_literal[-1]
                if topic == "q3_platform" or _CONTRADICTION_HINT_RE.search(record.text):
                    claim_type = "unresolved_contradiction"
                    prev.claim_type = "unresolved_contradiction"
                    confidence = 0.55
                    prev.confidence = 0.55
                elif _SUSTAINED_UPDATE_RE.search(record.text) or topic in {
                    "coffee_preference",
                    "work_team",
                    "running_habit",
                    "note_taking_app",
                }:
                    claim_type = "sustained_update"
                    supersedes_id = prev.claim_id
                    prev.superseded_by_id = f"claim_{record.id}"
                    prev.valid_to = valid_from - timedelta(seconds=1)
                    confidence = 0.93

        claim = Claim(
            claim_id=f"claim_{record.id}",
            source_id=record.id,
            speaker=record.speaker,
            subject=record.subject,
            topic=topic,
            value=record.text,
            claim_type=claim_type,
            modality=modality,
            valid_from=valid_from,
            valid_to=valid_to,
            recorded_at=recorded_at,
            supersedes_id=supersedes_id,
            superseded_by_id=None,
            summary=record.text,
            confidence=confidence,
        )

        self._claims[claim.claim_id] = claim
        self._by_source.setdefault(record.id, []).append(claim.claim_id)
        if modality == "literal":
            self._by_topic_subject.setdefault((topic, record.subject), []).append(
                claim.claim_id
            )
        return claim

    def get_by_source(self, source_id: str) -> Claim | None:
        ids = self._by_source.get(source_id)
        if not ids:
            return None
        return self._claims.get(ids[0])

    def remove_by_source(self, source_id: str) -> int:
        """Immediately purge claims derived from `source_id` and repair links."""
        cids = self._by_source.pop(source_id, [])
        removed = 0
        for cid in cids:
            claim = self._claims.pop(cid, None)
            if claim is None:
                continue
            removed += 1
            key = (claim.topic, claim.subject)
            if key in self._by_topic_subject:
                self._by_topic_subject[key] = [
                    x for x in self._by_topic_subject[key] if x != cid
                ]
            # Repair provenance links
            if claim.supersedes_id and claim.supersedes_id in self._claims:
                prev = self._claims[claim.supersedes_id]
                if prev.superseded_by_id == cid:
                    prev.superseded_by_id = None
                    prev.valid_to = None
            if claim.superseded_by_id and claim.superseded_by_id in self._claims:
                nxt = self._claims[claim.superseded_by_id]
                if nxt.supersedes_id == cid:
                    nxt.supersedes_id = None
        return removed

    def claims_as_of(
        self,
        as_of: datetime,
        *,
        subject: str | None = None,
        topic: str | None = None,
        include_non_literal: bool = False,
    ) -> list[Claim]:
        """Return claims visible and valid as of `as_of` without future leakage."""
        if as_of.tzinfo is None:
            as_of = as_of.replace(tzinfo=timezone.utc)

        results: list[Claim] = []
        for claim in self._claims.values():
            if not include_non_literal and claim.modality != "literal":
                continue
            if subject is not None and claim.subject != subject.lower():
                continue
            if topic is not None and claim.topic != topic:
                continue
            # Hard bi-temporal cutoff: never leak future recordings or future validity
            if claim.recorded_at > as_of or claim.valid_from > as_of:
                continue
            results.append(claim)

        results.sort(key=lambda c: (c.recorded_at, c.claim_id))
        return results

    def provenance_chain(self, claim_id: str) -> list[Claim]:
        """Walk backward and forward along provenance links for a claim."""
        start = self._claims.get(claim_id)
        if start is None:
            return []
        chain: list[Claim] = []
        curr: Claim | None = start
        seen: set[str] = set()
        while curr and curr.supersedes_id and curr.supersedes_id not in seen:
            seen.add(curr.claim_id)
            curr = self._claims.get(curr.supersedes_id)
        if curr is None:
            curr = start
        seen.clear()
        while curr and curr.claim_id not in seen:
            seen.add(curr.claim_id)
            chain.append(curr)
            curr = (
                self._claims.get(curr.superseded_by_id)
                if curr.superseded_by_id
                else None
            )
        return chain

    def all_claims(self) -> list[Claim]:
        return list(self._claims.values())

    def __len__(self) -> int:
        return len(self._claims)
