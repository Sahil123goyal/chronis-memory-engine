# Chronis — Temporal-Safe, Adversarially Hardened Memory Engine

End-to-end deterministic personal memory engine built for the **Chronis AI/ML Engineer Internship Assignment**.

Ingests messy, multi-speaker timestamped transcripts (`dataset.jsonl`), enforces privacy/consent **structurally before indexing**, isolates prompt injections and cross-speaker impersonations, tracks bi-temporal claim state with full provenance chains, retrieves via **BM25 + LSA Dense + Reciprocal Rank Fusion (RRF)** with speaker/subject/time-window reranking, and validates every outgoing JSON answer with a programmatic post-generation gate.

## Quick Start (Single Commands)

```powershell
# 1. Create virtual environment and install dependencies
uv venv --python 3.11 .venv
uv pip install -r requirements.txt

# 2. Run the full automated test suite (core + 8 adversarial red-team tests)
.venv\Scripts\python.exe -m pytest -v

# 3. Run the Hybrid vs. Naive Semantic-Only Baseline benchmark
.venv\Scripts\python.exe run_benchmark.py
```

*(On macOS/Linux, replace `.venv\Scripts\python.exe` with `.venv/bin/python`.)*

## Architecture Overview

```
TranscriptRecord (JSONL)
        │
        ▼
[1] PrivacyGate (privacy_gate.py)
    - Hard pre-retrieval filter for is_deleted / off_record
    - Permanent tombstone registry
        │
        ▼
[2] Sanitizer (sanitizer.py)
    - Quarantines indirect prompt injections & cross-speaker impersonations
    - Tags sarcasm & hypothetical modality
    - XML-escapes untrusted text for safe downstream consumption
        │
        ▼
[3] BiTemporalStore (temporal.py)
    - Tracks valid_from, valid_to, recorded_at, supersedes_id / superseded_by_id
    - Classifies: sustained_update | temporary_exception | unresolved_contradiction | time_scoped_fact
        │
        ▼
[4] HybridRetriever (retriever.py)
    - BM25Okapi (lexical + ticket codes + lightweight stemming)
    - Local Dense LSA (TF-IDF 1–2 grams + TruncatedSVD, L2-normalized)
    - Reciprocal Rank Fusion (RRF, k=20) + speaker/subject & as_of cutoff reranking
        │
        ▼
[5] LineageSummaryCache (privacy_gate.py)
    - Reverse-indexed by contributing source_ids
    - Immediate invalidation on engine.delete(id)
        │
        ▼
[6] Grounded Answer Synthesis + Post-Generation Validator (validator.py)
    - Verifies every cited evidence_id is allowed & retrieved
    - Blocks fabricated dates and medical/diagnostic/characterological labels
    - Forces status="insufficient_evidence" when evidence is weak, absent, or deleted
```

## Benchmark Results (18 Questions over 54 Synthetic Records)

Full per-question table: [benchmark_results.md](benchmark_results.md).

| System | Recall@3 | Recall@5 | MRR | Abstention Accuracy |
| --- | ---: | ---: | ---: | ---: |
| Naive Semantic-Only Baseline (LSA cosine) | 0.893 | 0.893 | 0.821 | 0.000 |
| **Hybrid Engine (BM25 + LSA + RRF + Subject/Time Rerank)** | **0.964** | **0.964** | **1.000** | **1.000** |

## Repository Checklist

- `src/chronis_memory/` — Core memory engine package (`models.py`, `privacy_gate.py`, `sanitizer.py`, `temporal.py`, `retriever.py`, `validator.py`, `engine.py`)
- `dataset.jsonl` — 54 synthetic multi-speaker records spanning Jan–Jun 2026 with planted edge cases
- `eval_questions.json` — 18 evaluation questions covering temporal, multi-hop, exact-keyword, speaker/subject traps, contradictions, false premises, and unanswerable/privacy probes
- `run_benchmark.py` & `benchmark_results.md` — Reproducible baseline comparison script and results
- `tests/test_memory_engine.py` — 9 core unit tests
- `tests/test_adversarial.py` — 8 automated adversarial red-teaming tests
- `adversarial_report.md` — Expected vs. pre-fix failure mode, root cause, and post-fix verification for all 8 adversarial cases
- `decisions.md` — Architecture rationale, rejected alternatives, structural guarantees, honest failure modes, and 50 → 10M scaling plan
- `AI_USAGE_LOG.md` — One-page AI usage disclosure
- `pyproject.toml` & `requirements.txt` — Packaging and dependency specs

## Remaining Submission Step (Manual)

- Record a maximum 10-minute walkthrough video demonstrating architecture, live `pytest -v` run, `run_benchmark.py` comparison, and key trade-offs.
- Fill in your name and any personal verification notes in [AI_USAGE_LOG.md](AI_USAGE_LOG.md).
