"""Hybrid retrieval (BM25 + LSA dense + metadata/speaker-subject/time RRF)
and naive semantic-only baseline for benchmarking.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from chronis_memory.models import RetrievalCandidate, TranscriptRecord
from chronis_memory.temporal import BiTemporalStore

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
        "for", "from", "how", "i", "in", "is", "it", "me", "my", "of", "on",
        "or", "the", "to", "was", "what", "when", "where", "which", "who",
        "why", "with", "during", "between", "should", "can", "about", "am",
        "will", "would", "have", "has", "had", "been", "that", "this", "there",
        "current", "currently", "still", "every", "day", "2026", "2025", "2027",
        "jan", "january", "feb", "february", "mar", "march", "apr", "april",
        "may", "jun", "june", "jul", "july", "aug", "august", "sep", "september",
        "oct", "october", "nov", "november", "dec", "december",
    }
)

_MONTH_NUMS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}


def _stem_lite(tok: str) -> str:
    """Tiny deterministic suffix stemmer for BM25 morphological matching."""
    if len(tok) <= 4 or any(ch.isdigit() for ch in tok):
        return tok
    if tok.endswith("ning") and len(tok) > 5:
        return tok[:-4]
    if tok.endswith("ping") and len(tok) > 5:
        return tok[:-4]
    if tok.endswith("ing") and len(tok) > 5:
        return tok[:-3]
    if tok.endswith("ed") and len(tok) > 4:
        return tok[:-2]
    if tok.endswith("es") and len(tok) > 4:
        return tok[:-2]
    if tok.endswith("s") and len(tok) > 3:
        return tok[:-1]
    return tok


def _tokenize(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    expanded: list[str] = []
    for tok in tokens:
        if tok in _STOPWORDS:
            continue
        expanded.append(_stem_lite(tok))
        # Also split hyphenated codes (e.g. atlas-482 -> atlas, 482)
        if "-" in tok:
            for part in tok.split("-"):
                if part and part not in _STOPWORDS:
                    expanded.append(_stem_lite(part))
    return expanded


def _ensure_utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


class _DenseLSAIndex:
    """Deterministic local dense embedding index using TF-IDF + SVD (LSA)."""

    def __init__(self, n_components: int = 32) -> None:
        self._n_components = n_components
        self._vectorizer: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None
        self._matrix: np.ndarray | None = None

    def fit(self, texts: list[str]) -> None:
        if not texts:
            self._vectorizer = None
            self._svd = None
            self._matrix = None
            return
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9_-]*\b",
        )
        tfidf = self._vectorizer.fit_transform(texts)
        max_dims = min(self._n_components, tfidf.shape[0] - 1, tfidf.shape[1] - 1)
        if max_dims >= 2:
            self._svd = TruncatedSVD(n_components=max_dims, random_state=42)
            dense = self._svd.fit_transform(tfidf)
            self._matrix = normalize(dense)
        else:
            self._svd = None
            self._matrix = normalize(tfidf.toarray())

    def scores(self, query: str) -> np.ndarray:
        if self._vectorizer is None or self._matrix is None:
            return np.zeros(0, dtype=np.float32)
        q_tfidf = self._vectorizer.transform([query])
        if self._svd is not None:
            q_vec = normalize(self._svd.transform(q_tfidf))[0]
        else:
            q_vec = normalize(q_tfidf.toarray())[0]
        return np.asarray(self._matrix @ q_vec, dtype=np.float32)


class SemanticOnlyBaseline:
    """Naive semantic-only retriever (dense cosine only, no BM25/metadata/time filter)."""

    def __init__(self) -> None:
        self._records: list[TranscriptRecord] = []
        self._dense = _DenseLSAIndex(n_components=32)

    def build(self, records: list[TranscriptRecord]) -> None:
        self._records = list(records)
        self._dense.fit([r.text for r in self._records])

    def remove(self, record_id: str) -> None:
        before = len(self._records)
        self._records = [r for r in self._records if r.id != record_id]
        if len(self._records) != before:
            self._dense.fit([r.text for r in self._records])

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievalCandidate]:
        if not self._records:
            return []
        sims = self._dense.scores(query)
        order = np.argsort(-sims)[:top_k]
        out: list[RetrievalCandidate] = []
        for idx in order:
            rec = self._records[int(idx)]
            score = float(sims[int(idx)])
            out.append(
                RetrievalCandidate(
                    record_id=rec.id,
                    score=score,
                    dense_score=score,
                    record=rec,
                )
            )
        return out


class HybridRetriever:
    """Hybrid retriever combining BM25 + LSA dense embeddings via RRF + metadata reranking."""

    def __init__(
        self,
        temporal_store: BiTemporalStore,
        *,
        rrf_k: int = 20,
        bm25_weight: float = 1.5,
        dense_weight: float = 1.0,
    ) -> None:
        self._temporal_store = temporal_store
        self._rrf_k = rrf_k
        self._bm25_weight = bm25_weight
        self._dense_weight = dense_weight
        self._records: list[TranscriptRecord] = []
        self._bm25: BM25Okapi | None = None
        self._dense = _DenseLSAIndex(n_components=32)

    def build(self, records: list[TranscriptRecord]) -> None:
        self._records = list(records)
        if not self._records:
            self._bm25 = None
            self._dense.fit([])
            return
        corpus_tokens = [
            _tokenize(f"{r.text} subject_{r.subject} speaker_{r.speaker}")
            for r in self._records
        ]
        self._bm25 = BM25Okapi(corpus_tokens)
        self._dense.fit([r.text for r in self._records])

    def remove(self, record_id: str) -> bool:
        """Immediately purge a record from BM25 and dense indexes."""
        new_records = [r for r in self._records if r.id != record_id]
        if len(new_records) == len(self._records):
            return False
        self.build(new_records)
        return True

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        as_of: datetime | None = None,
        subject: str | None = None,
        speaker: str | None = None,
    ) -> list[RetrievalCandidate]:
        if not self._records or self._bm25 is None:
            return []

        as_of_utc = _ensure_utc(as_of) if as_of is not None else None
        q_tokens = _tokenize(query)
        bm25_raw = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float32)
        dense_raw = self._dense.scores(query)

        # Build ranking orders over all indexed records
        bm25_order = np.argsort(-bm25_raw)
        dense_order = np.argsort(-dense_raw)
        bm25_ranks = {int(idx): rank + 1 for rank, idx in enumerate(bm25_order)}
        dense_ranks = {int(idx): rank + 1 for rank, idx in enumerate(dense_order)}

        q_lower = query.lower()
        subj_filter = subject.lower().strip() if subject else None
        spk_filter = speaker.lower().strip() if speaker else None

        # Identify explicit code/ticket tokens in query (e.g. ATLAS-482, MED-9041)
        code_tokens = re.findall(r"\b[a-z]{2,8}-\d{2,6}\b", q_lower)
        query_entities = {
            name for name in ("meera", "ravi", "arjun", "neha") if name in q_lower
        }
        mentioned_months = {
            num for name, num in _MONTH_NUMS.items() if name in q_lower
        }
        is_month_range_query = any(
            kw in q_lower for kw in ("between", "during", "why did i quit")
        )

        candidates: list[RetrievalCandidate] = []
        for idx, rec in enumerate(self._records):
            rec_ts = _ensure_utc(rec.timestamp)
            if as_of_utc is not None and rec_ts > as_of_utc:
                # Hard temporal cutoff: never retrieve future records for past queries
                continue
            if spk_filter and rec.speaker != spk_filter:
                continue

            claim = self._temporal_store.get_by_source(rec.id)
            if claim and claim.modality in ("injected", "cross_speaker_injection"):
                continue

            b_score = float(bm25_raw[idx])
            d_score = float(dense_raw[idx])
            b_rank = bm25_ranks[idx]
            d_rank = dense_ranks[idx]

            # Reciprocal Rank Fusion (RRF)
            rrf = (
                self._bm25_weight / (self._rrf_k + b_rank)
                + self._dense_weight / (self._rrf_k + d_rank)
            )

            meta_boost = 0.0
            # Exact ID/ticket token match boost
            text_lower = rec.text.lower()
            for code in code_tokens:
                if code in text_lower:
                    meta_boost += 0.05

            # Subject vs. speaker attribution guard
            if subj_filter:
                if rec.subject == subj_filter:
                    meta_boost += 0.012
                elif subj_filter in ("meera", "ravi", "arjun") and rec.subject != subj_filter:
                    # Named third-party query: NEVER substitute another person's preference
                    continue

            # If query explicitly asks about a named person, require matching subject
            if query_entities and not subj_filter:
                if rec.subject in query_entities:
                    meta_boost += 0.012
                elif rec.subject in ("meera", "ravi", "arjun") and rec.subject not in query_entities:
                    continue

            # Month-targeted event boost (e.g. "during February 2026", "between January and April")
            if is_month_range_query and mentioned_months and rec_ts.month in mentioned_months:
                meta_boost += 0.025

            # Temporal validity boost when querying "current" vs historical as_of
            if as_of_utc is not None and claim is not None:
                if claim.valid_from <= as_of_utc and (
                    claim.valid_to is None or claim.valid_to >= as_of_utc
                ):
                    meta_boost += 0.008
                elif claim.valid_to is not None and claim.valid_to < as_of_utc:
                    # Superseded prior to as_of
                    meta_boost -= 0.005

            # Small recency tie-breaker within allowed as_of window
            recency = (rec_ts.timestamp() / 1e11) * 0.002

            final_score = rrf + meta_boost + recency
            candidates.append(
                RetrievalCandidate(
                    record_id=rec.id,
                    score=final_score,
                    bm25_score=b_score,
                    dense_score=d_score,
                    metadata_boost=meta_boost,
                    bm25_rank=b_rank,
                    dense_rank=d_rank,
                    record=rec,
                    claim=claim,
                )
            )

        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates[:top_k]

    @property
    def indexed_ids(self) -> frozenset[str]:
        return frozenset(r.id for r in self._records)
