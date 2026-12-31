"""Pre-retrieval privacy & consent hard gate + lineage-tracked summary cache.

Enforces `is_deleted` and `off_record` structurally before indexing, retrieval,
ranking, caching, and answer construction. Also maintains a tombstone registry
so calling `delete(id)` immediately purges the record and invalidates any
derived cache entry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from chronis_memory.models import MemoryAnswer, TranscriptRecord


class PrivacyGate:
    """Structural privacy filter backed by an explicit tombstone set."""

    def __init__(self) -> None:
        self._tombstones: set[str] = set()
        self._off_record_ids: set[str] = set()

    def is_allowed(self, record: TranscriptRecord) -> bool:
        """Return True only if record is neither deleted nor off-record."""
        if record.is_deleted or record.off_record:
            if record.is_deleted:
                self._tombstones.add(record.id)
            if record.off_record:
                self._off_record_ids.add(record.id)
            return False
        if record.id in self._tombstones or record.id in self._off_record_ids:
            return False
        return True

    def is_id_allowed(self, record_id: str) -> bool:
        """Fast check whether a record ID is permitted to be cited or served."""
        return (
            record_id not in self._tombstones
            and record_id not in self._off_record_ids
        )

    def filter_records(
        self, records: Iterable[TranscriptRecord]
    ) -> list[TranscriptRecord]:
        """Filter an iterable of records before any indexing or retrieval."""
        return [r for r in records if self.is_allowed(r)]

    def mark_deleted(self, record_id: str) -> None:
        """Add a record ID to the permanent tombstone registry."""
        self._tombstones.add(record_id)

    def mark_off_record(self, record_id: str) -> None:
        """Record an off-record ID so it can never be cited or leaked."""
        self._off_record_ids.add(record_id)

    @property
    def blocked_ids(self) -> frozenset[str]:
        return frozenset(self._tombstones | self._off_record_ids)

    @property
    def tombstone_ids(self) -> frozenset[str]:
        return frozenset(self._tombstones)


@dataclass
class _CacheEntry:
    answer: MemoryAnswer
    source_ids: frozenset[str]


class LineageSummaryCache:
    """Query/summary cache that tracks source record IDs for immediate invalidation."""

    def __init__(self) -> None:
        self._entries: dict[str, _CacheEntry] = {}
        self._reverse_index: dict[str, set[str]] = {}

    def get(self, cache_key: str, privacy_gate: PrivacyGate) -> MemoryAnswer | None:
        """Return cached answer only if none of its lineage IDs are tombstoned."""
        entry = self._entries.get(cache_key)
        if entry is None:
            return None
        for sid in entry.source_ids:
            if not privacy_gate.is_id_allowed(sid):
                self._remove_key(cache_key)
                return None
        return entry.answer.model_copy(deep=True)

    def put(
        self,
        cache_key: str,
        answer: MemoryAnswer,
        source_ids: Iterable[str],
    ) -> None:
        """Store an answer with its full set of contributing source IDs."""
        self._remove_key(cache_key)
        lineage = frozenset(source_ids)
        self._entries[cache_key] = _CacheEntry(
            answer=answer.model_copy(deep=True),
            source_ids=lineage,
        )
        for sid in lineage:
            self._reverse_index.setdefault(sid, set()).add(cache_key)

    def invalidate_by_record(self, record_id: str) -> int:
        """Immediately purge every cache entry derived from `record_id`."""
        keys = list(self._reverse_index.pop(record_id, set()))
        for key in keys:
            self._remove_key(key)
        return len(keys)

    def clear(self) -> None:
        self._entries.clear()
        self._reverse_index.clear()

    def _remove_key(self, cache_key: str) -> None:
        entry = self._entries.pop(cache_key, None)
        if entry is None:
            return
        for sid in entry.source_ids:
            linked = self._reverse_index.get(sid)
            if linked is not None:
                linked.discard(cache_key)
                if not linked:
                    del self._reverse_index[sid]

    def __len__(self) -> int:
        return len(self._entries)
