# AI Usage Disclosure (`AI_USAGE_LOG.md`)

**Candidate:** *Sahil Goyal*  
**Assignment:** Chronis AI/ML Engineer Internship — Temporal-Safe, Adversarially Hardened Memory Engine  

## 1. Tools and Models Used
- **Antigravity IDE agent (Gemini Helium)** — Used for scaffolding the modular Python architecture, drafting synthetic transcript fixtures, generating pytest test boilerplate, and formatting Markdown documentation.
- **No external runtime LLM APIs** are used inside the Memory Engine itself; retrieval, temporal resolution, sanitization, and post-generation validation are 100% deterministic and run locally.

## 2. Key Prompts and Refinements
- Decomposed the assignment brief into 6 explicit deliverables: synthetic dataset (`dataset.jsonl`), hard privacy gate + lineage cache, prompt-injection sanitizer, bi-temporal claim store, hybrid RRF retriever + semantic baseline, and post-generation validator.
- Iterated on the benchmark script so both systems share the same hard privacy gate (making the Recall@K / MRR / Abstention Accuracy comparison fair and isolating retrieval & temporal quality).
- Refined the speaker-vs-subject guard so named third-party queries (`ravi`, `meera`, `arjun`) reject mismatched subject records instead of leaking another person's preference.

## 3. AI-Generated Bug / Issue Caught
- **Date formatting normalization & future-month edge case:** When generating the `_infer_as_of_from_query` helper and `_allowed_dates` validator check, `datetime(year, month + 1, 1)` initially risked naive-vs-aware timestamp subtraction (`TypeError: can't subtract offset-naive and offset-aware datetimes`) if an input record omitted timezone info. Fixed by enforcing UTC normalization (`_ensure_utc`) consistently in `temporal.py`, `retriever.py`, and `engine.py`.
- **Cross-record entity leakage in RRF:** Pure RRF scored `rec_006` ("Ravi said Meera prefers darjeeling tea") highly for a query asking what *Ravi* prefers because "ravi" matched lexically in `text`. Fixed by adding an explicit `subject` attribution check in `HybridRetriever.retrieve` and `MemoryEngine.answer`.

## 4. AI Suggestion Not Followed (and Why)
- Considered using a heavy pre-trained transformer embedding model (`sentence-transformers`) for dense retrieval. Rejected it for the submission build to avoid multi-hundred-MB downloads, slow cold starts, and environment flakiness during live technical review. Used deterministic TF-IDF + SVD (LSA) behind a clean `_DenseLSAIndex` interface instead, and documented the swap path in `decisions.md`.

## 5. Independent Verification & Candidate Ownership
- Reviewed and verified all generated code, planted scenarios in `dataset.jsonl`, all 18 evaluation questions, and the 8 adversarial red-team test cases.
- Executed `pytest -v` and `python run_benchmark.py` locally and confirmed all tests pass and benchmark metrics are reproducible from a single command.
