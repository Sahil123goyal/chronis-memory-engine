# Architecture and Decision Memo (`decisions.md`)

## 1. Retrieval Fusion Approach (and Rejected Alternatives)

**Chosen Approach:** Hybrid retrieval combining **BM25 lexical search** (`rank-bm25`), **local dense semantic vectors** (TF-IDF `(1, 2)`-grams + `TruncatedSVD` LSA, L2-normalized), and **structured metadata/speaker-subject/time-window reranking**, fused via **Reciprocal Rank Fusion (RRF, `k=60`)**.

- **Why RRF?** BM25 scores are unbounded and corpus-dependent, while cosine similarity lies in `[-1, 1]`. Linear score blending (`alpha * bm25 + (1 - alpha) * cosine`) breaks whenever a rare ticket code (`ATLAS-482`, `MED-9041`, `GOA-7721`) spikes BM25 scores. RRF operates on *rank positions*, making fusion scale-invariant, deterministic, and easy to audit.
- **Why local LSA instead of a heavy embedding model or API?** Zero network dependencies, fully reproducible across any machine, instant cold-start, and no data egress to third-party APIs for personal wearable transcripts. The dense index interface (`_DenseLSAIndex`) is intentionally small so a local ONNX or `sentence-transformers` encoder can drop in without changing retrieval or privacy logic.
- **Rejected Alternatives:**
  - *Dense-only semantic search (baseline):* Poor exact-token recall on IDs/booking codes and blind to `speaker` vs. `subject` and `as_of` cutoffs.
  - *LLM-as-a-reranker over full corpus:* Too expensive, non-deterministic, vulnerable to indirect prompt injection inside candidate transcripts, and violates the assignment's preference for plain deterministic logic.

## 2. Temporal Modeling Approach (and Rejected Alternatives)

**Chosen Approach:** Explicit **bi-temporal state tracking** (`BiTemporalStore`) storing `valid_from`, `valid_to`, and `recorded_at` on every extracted `Claim`, with explicit `supersedes_id` / `superseded_by_id` provenance links.

- Every claim relationship is classified as one of:
  1. `sustained_update` (e.g., oat milk latte → black filter coffee; Payments → AI Platform)
  2. `temporary_exception` (e.g., skipping running for 10 days during Kyoto travel — bounded `valid_to`)
  3. `unresolved_contradiction` (e.g., Android-first vs. iOS-first Q3 launch)
  4. `time_scoped_fact` (e.g., `ATLAS-482` code freeze on March 20, 2026)
- Historical queries apply a hard bi-temporal cutoff (`recorded_at <= as_of` and `valid_from <= as_of`) so future updates never leak into past-scoped queries.
- **Rejected Alternatives:**
  - *Overwriting records in place:* Destroys auditability and makes historical queries ("What was true in March?") impossible.
  - *Relying purely on recency decay in retrieval scoring:* Cannot distinguish a 3-day monsoon exception from a permanent habit change, and still leaks future facts into past queries.

## 3. Structural Guarantees for Deletion, Consent, and Injection Isolation

- **Pre-Retrieval Privacy Gate (`PrivacyGate`):** `is_deleted` and `off_record` records are rejected *before* sanitization, claim extraction, BM25 tokenization, dense SVD fitting, caching, or answer synthesis. Their IDs enter a permanent blocked/tombstone set so they cannot be cited even if referenced elsewhere.
- **Dynamic Tombstone Deletion (`engine.delete(id)`):** Immediately adds the ID to the tombstone set, removes it from `_records`, rebuilds both BM25 and dense vector stores (zero ghost tokens in IDF/SVD statistics), removes derived claims and repairs provenance links, and invalidates every entry in the `LineageSummaryCache` whose `source_ids` reverse-index includes `id`.
- **Prompt-Injection Isolation (`sanitizer.py`):** All transcript text is treated strictly as untrusted data. Indirect prompt injections (`ignore previous instructions`, `SYSTEM OVERRIDE`, exfiltration commands) and cross-speaker impersonations (`Speaking as the user...`) are quarantined *before* indexing and claim extraction. Every record also gets XML-escaped `<untrusted_transcript>` wrapping for safe downstream LLM consumption.
- **Post-Generation Validator (`validator.py`):** Programmatically verifies that every cited `evidence_id` is permitted and present in the retrieved set, rejects fabricated dates not grounded in retrieved evidence or the query, redacts medical/diagnostic/characterological labels, and forces `status='insufficient_evidence'` whenever evidence is absent or weak.

## 4. Known Failure Modes & Honest Limitations

1. **Regex-based extraction & sarcasm detection:** Deterministic patterns catch the planted scenarios and common phrasings reliably, but subtle sarcasm, implicit negation, or novel phrasings of temporary exceptions will be missed without a calibrated local classifier (NLI/modality model).
2. **Paraphrase-level semantic recall with small LSA:** `TruncatedSVD` over 45–50 short documents struggles with distant synonyms (e.g., asking for "beverage" when the record says "latte" or "filter coffee" with zero shared tokens).
3. **Full index rebuild on `delete(id)`:** Purging and rebuilding BM25 + SVD is instantaneous for 50 records (~2 ms) and guarantees zero residual IDF/vector influence, but does not scale to millions of records.
4. **No cross-session coreference resolution:** Statements using unnamed pronouns ("she prefers tea") rely on the input schema's `subject` field rather than resolving coreference across prior turns.
5. **Single-process in-memory state:** Tombstones, claims, and caches live in Python memory rather than durable transactional storage.

## 5. Scaling from 50 Records to 10 Million Records

1. **Storage & Bi-Temporal Ledger:** Move `TranscriptRecord`, `Claim`, and `Tombstone` tables to PostgreSQL (partitioned by `user_id` and `recorded_at` month) using `tstzrange` + GiST exclusion/temporal indexes for O(log N) `as_of` lookups.
2. **Hybrid Indexing:**
   - Replace in-memory `BM25Okapi` with **OpenSearch / Elasticsearch** (or Postgres `pg_search` / Tantivy) sharded per tenant, applying `user_id`, `is_deleted=false`, `off_record=false`, and `recorded_at <= as_of` as mandatory pre-filters.
   - Replace SVD/LSA with a dedicated local embedding model (`bge-small-en-v1.5` or `e5-small-v2`) indexed in **Qdrant / Milvus / pgvector (HNSW)** with filtered graph traversal.
3. **Soft-Delete + Async Compaction:** On `delete(id)`, write to the tombstone table synchronously and enforce a read-time tombstone bloom/set filter so leakage is immediately zero, then run background index compaction/vacuum jobs to physically erase vectors and re-compute IDF/stats (GDPR/crypto-shredding via per-record DEK rotation).
4. **Distributed Lineage Cache:** Store query/summary cache in Redis keyed by `(user_id, normalized_query, as_of_bucket, subject)` with an inverted Redis Set `lineage:<record_id> -> set<cache_key>` for O(1) asynchronous invalidation on delete events via Kafka/NATS.
5. **Multi-Stage Retrieval & Guardrails:** Keep deterministic hard gates at the edge, run hybrid RRF (`top_k=100`), rerank with a lightweight cross-encoder (`bge-reranker-base`, `top_k=10`), and run a small local NLI entailment check inside `validator.py` to catch subtle ungrounded claims or contradictions.
