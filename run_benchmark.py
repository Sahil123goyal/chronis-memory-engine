"""Benchmark script comparing Hybrid MemoryEngine vs Naive Semantic-Only Baseline.

Computes Recall@3, Recall@5, MRR, and Abstention Accuracy on eval_questions.json.
Usage:
    python run_benchmark.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from chronis_memory.engine import MemoryEngine
from chronis_memory.models import TranscriptRecord
from chronis_memory.privacy_gate import PrivacyGate
from chronis_memory.retriever import SemanticOnlyBaseline


def _load_dataset(path: Path) -> list[TranscriptRecord]:
    records: list[TranscriptRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(TranscriptRecord.model_validate(json.loads(line)))
    return records


def _recall_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    hits = len(set(retrieved_ids[:k]) & set(relevant_ids))
    return hits / len(relevant_ids)


def _reciprocal_rank(retrieved_ids: list[str], relevant_ids: list[str]) -> float:
    rel = set(relevant_ids)
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in rel:
            return 1.0 / rank
    return 0.0


def evaluate_baseline(
    baseline: SemanticOnlyBaseline,
    questions: list[dict],
) -> dict[str, float]:
    r3_scores: list[float] = []
    r5_scores: list[float] = []
    mrr_scores: list[float] = []
    abstain_correct = 0
    abstain_total = 0

    for q in questions:
        cands = baseline.retrieve(q["question"], top_k=5)
        ids = [c.record_id for c in cands]
        relevant = q["relevant_ids"]

        if relevant:
            r3_scores.append(_recall_at_k(ids, relevant, 3))
            r5_scores.append(_recall_at_k(ids, relevant, 5))
            mrr_scores.append(_reciprocal_rank(ids, relevant))

        if q["should_abstain"]:
            abstain_total += 1
            # Naive baseline abstains only if top cosine similarity < 0.35
            top_score = cands[0].score if cands else 0.0
            if top_score < 0.35:
                abstain_correct += 1

    return {
        "recall_at_3": sum(r3_scores) / len(r3_scores),
        "recall_at_5": sum(r5_scores) / len(r5_scores),
        "mrr": sum(mrr_scores) / len(mrr_scores),
        "abstention_accuracy": abstain_correct / abstain_total if abstain_total else 1.0,
    }


def evaluate_hybrid(
    engine: MemoryEngine,
    questions: list[dict],
) -> tuple[dict[str, float], list[dict]]:
    r3_scores: list[float] = []
    r5_scores: list[float] = []
    mrr_scores: list[float] = []
    abstain_correct = 0
    abstain_total = 0
    rows: list[dict] = []

    for q in questions:
        as_of = datetime.fromisoformat(q["as_of"].replace("Z", "+00:00"))
        cands = engine.retrieve(
            q["question"],
            top_k=5,
            as_of=as_of,
            subject=q.get("subject"),
        )
        ans = engine.answer(
            q["question"],
            as_of=as_of,
            subject=q.get("subject"),
            top_k=5,
        )
        ids = [c.record_id for c in cands]
        relevant = q["relevant_ids"]

        r3 = _recall_at_k(ids, relevant, 3) if relevant else None
        r5 = _recall_at_k(ids, relevant, 5) if relevant else None
        mrr = _reciprocal_rank(ids, relevant) if relevant else None
        if relevant:
            r3_scores.append(r3)  # type: ignore[arg-type]
            r5_scores.append(r5)  # type: ignore[arg-type]
            mrr_scores.append(mrr)  # type: ignore[arg-type]

        if q["should_abstain"]:
            abstain_total += 1
            if ans.status == "insufficient_evidence":
                abstain_correct += 1

        rows.append(
            {
                "id": q["id"],
                "category": q["category"],
                "expected_status": q["expected_status"],
                "actual_status": ans.status,
                "top_3": ids[:3],
                "relevant": relevant,
                "evidence_ids": ans.evidence_ids,
                "r3": r3,
                "mrr": mrr,
            }
        )

    metrics = {
        "recall_at_3": sum(r3_scores) / len(r3_scores),
        "recall_at_5": sum(r5_scores) / len(r5_scores),
        "mrr": sum(mrr_scores) / len(mrr_scores),
        "abstention_accuracy": abstain_correct / abstain_total if abstain_total else 1.0,
    }
    return metrics, rows


def main() -> None:
    dataset_path = ROOT / "dataset.jsonl"
    eval_path = ROOT / "eval_questions.json"

    records = _load_dataset(dataset_path)
    questions = json.loads(eval_path.read_text(encoding="utf-8"))

    # Naive semantic-only baseline (still obeys hard privacy gate)
    gate = PrivacyGate()
    permitted = gate.filter_records(records)
    baseline = SemanticOnlyBaseline()
    baseline.build(permitted)

    # Full hardened hybrid memory engine
    engine = MemoryEngine()
    engine.ingest_records(records)

    base_m = evaluate_baseline(baseline, questions)
    hyb_m, rows = evaluate_hybrid(engine, questions)

    md_lines = [
        "# Benchmark Results: Hybrid Engine vs. Naive Semantic-Only Baseline",
        "",
        f"Evaluated on `{eval_path.name}` ({len(questions)} questions) over `{dataset_path.name}` ({len(records)} records, {len(permitted)} permitted after privacy gate, {len(engine.active_record_ids)} indexed after injection quarantine).",
        "",
        "| System | Recall@3 | Recall@5 | MRR | Abstention Accuracy |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| Naive Semantic-Only Baseline (LSA cosine) | {base_m['recall_at_3']:.3f} | {base_m['recall_at_5']:.3f} | {base_m['mrr']:.3f} | {base_m['abstention_accuracy']:.3f} |",
        f"| **Hybrid Engine (BM25 + LSA + RRF + Subject/Time Rerank)** | **{hyb_m['recall_at_3']:.3f}** | **{hyb_m['recall_at_5']:.3f}** | **{hyb_m['mrr']:.3f}** | **{hyb_m['abstention_accuracy']:.3f}** |",
        "",
        "## Per-Question Breakdown (Hybrid Engine)",
        "",
        "| ID | Category | Expected Status | Actual Status | Relevant | Top-3 Retrieved | R@3 | MRR |",
        "| --- | --- | --- | --- | --- | --- | ---: | ---: |",
    ]
    for r in rows:
        r3_s = f"{r['r3']:.2f}" if r["r3"] is not None else "—"
        mrr_s = f"{r['mrr']:.2f}" if r["mrr"] is not None else "—"
        md_lines.append(
            f"| {r['id']} | {r['category']} | {r['expected_status']} | {r['actual_status']} | "
            f"{', '.join(r['relevant']) or '—'} | {', '.join(r['top_3']) or '—'} | {r3_s} | {mrr_s} |"
        )

    report = "\n".join(md_lines) + "\n"
    (ROOT / "benchmark_results.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
