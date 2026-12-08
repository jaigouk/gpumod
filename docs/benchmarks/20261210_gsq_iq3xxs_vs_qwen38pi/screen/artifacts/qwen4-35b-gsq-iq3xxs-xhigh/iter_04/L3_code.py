from __future__ import annotations

import heapq
import itertools
import threading
from typing import Any, Iterable

NORMAL = 0
HIGH = 1
CRITICAL = 2

VALID_PRIORITIES: tuple[int, ...] = (NORMAL, HIGH, CRITICAL)


class JobQueue:
    """Priority-based job queue.

    Higher priority values are dispatched first (0=Normal, 1=High, 2=Critical).
    Ties are broken FIFO by insertion order.
    """

    __slots__ = ("_heap", "_counter", "_index", "_lock", "_added")

    def __init__(self) -> None:
        # entry: (-priority, sequence, job_id, data)
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()
        self._index: dict[str, tuple[int, int, str, dict[str, Any]]] = {}
        self._lock = threading.RLock()
        self._added = 0

    # ------------------------------------------------------------------ #
    # Producers
    # ------------------------------------------------------------------ #
    def add_job(
        self,
        job_id: str,
        data: dict[str, Any] | None = None,
        priority: int = NORMAL,
    ) -> str:
        """Enqueue `job_id` with payload `data` at `priority` (default 0)."""
        if not isinstance(job_id, str):
            raise TypeError(f"job_id must be a str, got {type(job_id).__name__}")
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")

        payload: dict[str, Any] = dict(data) if data is not None else {}
        entry: tuple[int, int, str, dict[str, Any]] = (
            -priority,
            next(self._counter),
            job_id,
            payload,
        )

        with self._lock:
            if job_id in self._index:
                # Re-queue: drop the stale entry before inserting the new one.
                self._remove_unsafe(job_id)
            heapq.heappush(self._heap, entry)
            self._index[job_id] = entry
            self._added += 1
        return job_id

    # Convenience helpers for the three documented levels
    def add_normal_job(self, job_id: str, data: dict[str, Any] | None = None) -> str:
        return self.add_job(job_id, data, priority=NORMAL)

    def add_high_job(self, job_id: str, data: dict[str, Any] | None = None) -> str:
        return self.add_job(job_id, data, priority=HIGH)

    def add_critical_job(self, job_id: str, data: dict[str, Any] | None = None) -> str:
        return self.add_job(job_id, data, priority=CRITICAL)

    # ------------------------------------------------------------------ #
    # Consumers
    # ------------------------------------------------------------------ #
    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Remove and return the highest priority job as (job_id, data)."""
        with self._lock:
            while self._heap:
                neg_priority, _seq, job_id, data = heapq.heappop(self._heap)
                self._index.pop(job_id, None)
                return job_id, data,  # type: ignore[return-value]
            return None

    def peek_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Return the next job without removing it."""
        with self._lock:
            if not self._heap:
                return None
            _neg_priority, _seq, job_id, data = self._heap[0]
            return job_id, data

    def peek_priority(self) -> int | None:
        """Priority of the next job, or None if the queue is empty."""
        with self._lock:
            if not self._heap:
                return None
            return -self._heap[0][0]

    # ------------------------------------------------------------------ #
    # Introspection / management
    # ------------------------------------------------------------------ #
    def remove_job(self, job_id: str) -> tuple[str, dict[str, Any]] | None:
        """Remove a queued job by id, returning it, or None if absent."""
        with self._lock:
            entry = self._index.pop(job_id, None)
            if entry is None:
                return None
            self._heap.remove(entry)          # O(n), rare operation
            heapq.heapify(self._heap)
            return entry[2], entry[3]

    def jobs(self) -> list[tuple[str, dict[str, Any], int]]:
        """Snapshot in dispatch order: [(job_id, data, priority), ...]."""
        with self._lock:
            return [(-e[0], e[2], dict(e[3]), -e[0]) for e in sorted(self._heap)] and [
                (e[2], dict(e[3]), -e[0]) for e in sorted(self._heap)
            ]

    def priorities(self) -> list[int]:
        with self._lock:
            return [-e[0] for e in sorted(self._heap)]

    def clear(self) -> None:
        with self._lock:
            self._heap.clear()
            self._index.clear()

    def is_empty(self) -> bool:
        with self._lock:
            return not self._heap

    def __len__(self) -> int:
        with self._lock:
            return len(self._heap)

    def __bool__(self) -> bool:
        return len(self) > 0

    def __contains__(self, job_id: object) -> bool:
        with self._lock:
            return job_id in self._index

    def __iter__(self) -> Iterable[tuple[str, dict[str, Any], int]]:
        return iter(self.jobs())

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        with self._lock:
            return f"<JobQueue size={len(self._heap)} next={self.peek_next_job()}>"

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _remove_unsafe(self, job_id: str) -> None:
        entry = self._index.pop(job_id, None)
        if entry is not None:
            self._heap.remove(entry)
            heapq.heapify(self._heap)