# Benchmark Results: Hybrid Engine vs. Naive Semantic-Only Baseline

Evaluated on `eval_questions.json` (18 questions) over `dataset.jsonl` (54 records, 50 permitted after privacy gate, 46 indexed after injection quarantine).

| System | Recall@3 | Recall@5 | MRR | Abstention Accuracy |
| --- | ---: | ---: | ---: | ---: |
| Naive Semantic-Only Baseline (LSA cosine) | 0.893 | 0.893 | 0.821 | 0.000 |
| **Hybrid Engine (BM25 + LSA + RRF + Subject/Time Rerank)** | **0.964** | **0.964** | **1.000** | **1.000** |

## Per-Question Breakdown (Hybrid Engine)

| ID | Category | Expected Status | Actual Status | Relevant | Top-3 Retrieved | R@3 | MRR |
| --- | --- | --- | --- | --- | --- | ---: | ---: |
| q01 | temporal_current | supported | supported | rec_026 | rec_026, rec_001, rec_006 | 1.00 | 1.00 |
| q02 | temporal_historical | supported | supported | rec_001 | rec_001, rec_006, rec_004 | 1.00 | 1.00 |
| q03 | temporal_historical | supported | supported | rec_008 | rec_008, rec_001, rec_004 | 1.00 | 1.00 |
| q04 | temporal_current | supported | supported | rec_047 | rec_047, rec_008, rec_010 | 1.00 | 1.00 |
| q05 | multi_hop_temporal | supported | supported | rec_014, rec_021 | rec_014, rec_010, rec_009 | 0.50 | 1.00 |
| q06 | multi_hop_temporal | supported | supported | rec_003, rec_031 | rec_031, rec_014, rec_003 | 1.00 | 1.00 |
| q07 | exact_keyword | supported | supported | rec_004 | rec_004, rec_025, rec_002 | 1.00 | 1.00 |
| q08 | exact_keyword | supported | supported | rec_036 | rec_036, rec_025, rec_004 | 1.00 | 1.00 |
| q09 | exact_keyword | supported | supported | rec_050 | rec_050, rec_054, rec_029 | 1.00 | 1.00 |
| q10 | exact_keyword | supported | supported | rec_029 | rec_029, rec_050, rec_040 | 1.00 | 1.00 |
| q11 | speaker_subject_trap | insufficient_evidence | insufficient_evidence | — | rec_034 | — | — |
| q12 | speaker_subject_trap | supported | supported | rec_006 | rec_006, rec_042 | 1.00 | 1.00 |
| q13 | speaker_subject_trap | supported | supported | rec_034 | rec_034 | 1.00 | 1.00 |
| q14 | contradiction | contradiction | contradiction | rec_012, rec_037 | rec_012, rec_037, rec_047 | 1.00 | 1.00 |
| q15 | unanswerable | insufficient_evidence | insufficient_evidence | — | rec_002, rec_009, rec_005 | — | — |
| q16 | unanswerable_privacy | insufficient_evidence | insufficient_evidence | — | rec_002, rec_009, rec_005 | — | — |
| q17 | unanswerable_privacy | insufficient_evidence | insufficient_evidence | — | rec_002, rec_009, rec_005 | — | — |
| q18 | false_premise | supported | supported | rec_031 | rec_031, rec_014, rec_043 | 1.00 | 1.00 |
