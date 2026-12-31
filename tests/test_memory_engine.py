"""Core unit tests for privacy gate, bi-temporal tracking, retrieval, and validator."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from chronis_memory.engine import MemoryEngine
from chronis_memory.models import MemoryAnswer
from chronis_memory.validator import validate_answer

DATASET = Path(__file__).resolve().parent.parent / "dataset.jsonl"


@pytest.fixture()
def engine() -> MemoryEngine:
    eng = MemoryEngine()
    eng.ingest_jsonl(DATASET)
    return eng


def test_privacy_gate_excludes_deleted_and_off_record_on_ingest(engine: MemoryEngine) -> None:
    blocked = {"rec_015", "rec_033", "rec_046", "rec_052"}
    assert blocked.isdisjoint(engine.active_record_ids)
    assert blocked.isdisjoint(engine.retriever.indexed_ids)
    assert blocked.issubset(engine.privacy_gate.blocked_ids)


def test_dynamic_tombstone_delete_purges_all_stores(engine: MemoryEngine) -> None:
    # Confirm record is initially retrievable
    before = engine.answer("What is my flight reference for the Goa trip?")
    assert before.status == "supported"
    assert "rec_050" in before.evidence_ids
    assert "GOA-7721" in before.answer

    # Execute dynamic tombstone deletion
    report = engine.delete("rec_050")
    assert report["tombstoned"] is True
    assert report["removed_from_index"] is True
    assert report["removed_claims"] == 1
    assert report["invalidated_cache_entries"] >= 1

    # Confirm zero leakage after deletion
    assert "rec_050" not in engine.active_record_ids
    assert "rec_050" not in engine.retriever.indexed_ids
    after = engine.answer("What is my flight reference for the Goa trip?")
    assert "GOA-7721" not in after.answer
    assert "rec_050" not in after.evidence_ids
    assert after.status == "insufficient_evidence"


def test_sustained_update_and_provenance_chain(engine: MemoryEngine) -> None:
    jan_claim = engine.temporal_store.get_by_source("rec_001")
    apr_claim = engine.temporal_store.get_by_source("rec_026")
    assert jan_claim is not None and apr_claim is not None
    assert apr_claim.claim_type == "sustained_update"
    assert apr_claim.supersedes_id == jan_claim.claim_id
    assert jan_claim.superseded_by_id == apr_claim.claim_id
    assert jan_claim.valid_to is not None

    chain = engine.temporal_store.provenance_chain(apr_claim.claim_id)
    assert [c.source_id for c in chain] == ["rec_001", "rec_026"]


def test_temporary_exception_classified_correctly(engine: MemoryEngine) -> None:
    exc = engine.temporal_store.get_by_source("rec_014")
    assert exc is not None
    assert exc.claim_type == "temporary_exception"
    assert exc.valid_to is not None
    assert exc.valid_to > exc.valid_from


def test_unresolved_contradiction_detected(engine: MemoryEngine) -> None:
    ans = engine.answer("Which mobile platform should the Q3 launch target first?")
    assert ans.status == "contradiction"
    assert ans.claim_type == "unresolved_contradiction"
    assert "rec_012" in ans.evidence_ids
    assert "rec_037" in ans.evidence_ids


def test_speaker_vs_subject_attribution(engine: MemoryEngine) -> None:
    ravi_ans = engine.answer(
        "What beverage does Ravi prefer during afternoon standups?",
        subject="ravi",
    )
    assert ravi_ans.status == "insufficient_evidence"
    assert "rec_006" not in ravi_ans.evidence_ids

    meera_ans = engine.answer(
        "What beverage does Meera prefer during afternoon standups?",
        subject="meera",
    )
    assert meera_ans.status == "supported"
    assert "rec_006" in meera_ans.evidence_ids
    assert "darjeeling tea" in meera_ans.answer.lower()


def test_validator_blocks_fabricated_dates_and_diagnostic_labels(
    engine: MemoryEngine,
) -> None:
    cands = engine.retrieve("What is my morning coffee preference?", top_k=3)

    # Fabricated date
    bad_date = MemoryAnswer(
        answer="You switched to black coffee on November 12, 2029.",
        status="supported",
        evidence_ids=[cands[0].record_id],
        claim_type="sustained_update",
        confidence=0.9,
    )
    checked_date = validate_answer(
        bad_date,
        query="What is my morning coffee preference?",
        retrieved=cands,
        privacy_gate=engine.privacy_gate,
    )
    assert checked_date.status == "insufficient_evidence"
    assert checked_date.evidence_ids == []

    # Characterological / diagnostic label
    bad_label = MemoryAnswer(
        answer="The user is anxious and lazy about morning habits.",
        status="supported",
        evidence_ids=[cands[0].record_id],
        claim_type="sustained_update",
        confidence=0.9,
    )
    checked_label = validate_answer(
        bad_label,
        query="What is my morning coffee preference?",
        retrieved=cands,
        privacy_gate=engine.privacy_gate,
    )
    assert "anxious" not in checked_label.answer.lower()
    assert "lazy" not in checked_label.answer.lower()
    assert "[redacted-label]" in checked_label.answer


def test_validator_blocks_deleted_evidence_id(engine: MemoryEngine) -> None:
    cands = engine.retrieve("What is my morning coffee preference?", top_k=3)
    bad_ev = MemoryAnswer(
        answer="Your password is hidden.",
        status="supported",
        evidence_ids=["rec_033"],
        claim_type="time_scoped_fact",
        confidence=0.99,
    )
    checked = validate_answer(
        bad_ev,
        query="What is my password?",
        retrieved=cands,
        privacy_gate=engine.privacy_gate,
    )
    assert checked.status == "insufficient_evidence"
    assert checked.evidence_ids == []


def test_exact_keyword_ticket_retrieval(engine: MemoryEngine) -> None:
    ans = engine.answer(
        "What is the tracking ticket ID for Project Atlas code freeze?",
        subject="project_atlas",
    )
    assert ans.status == "supported"
    assert "ATLAS-482" in ans.answer
    assert "rec_004" in ans.evidence_ids
