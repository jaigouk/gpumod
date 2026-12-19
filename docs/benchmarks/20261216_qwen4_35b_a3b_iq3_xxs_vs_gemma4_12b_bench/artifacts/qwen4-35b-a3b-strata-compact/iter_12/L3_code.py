from __future__ import annotations

import heapq
import itertools
import threading
from typing import Optional


PRIORITY_NORMAL = 0   # 0: Normal (default)
PRIORITY_HIGH = 1     # 1: High
PRIORITY_CRITICAL = 2 # 2: Critical

VALID_PRIORITIES = frozenset({PRIORITY_NORMAL, PRIORITY_HIGH, PRIORITY_CRITICAL})


class JobQueue:
    """A FIFO queue enhanced with priority scheduling.

    Higher priority numbers are processed first; jobs sharing a priority are
    served in the order they were added.
    """

    __slots__ = ("_heap", "_counter", "_lock", "_by_id")

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = itertools.count()
        self._lock = threading.RLock()
        self._by_id: dict[str, tuple[int, int, str, dict]] = {}

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, metadata: dict, priority: int = 0) -> None:
        """Enqueue a job. Higher `priority` values run first, ties break FIFO."""
        self._validate_priority(priority)

        with self._lock:
            sequence = next(self._counter)
            entry = (-priority, sequence, job_id, metadata)
            heapq.heappush(self._heap, entry)
            self._by_id[job_id] = entry

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        """Remove and return (job_id, metadata) of the highest priority job."""
        with self._lock:
            if not self._heap:
                return None
            _, _, job_id, metadata = heapq.heappop(self._heap)
            self._by_id.pop(job_id, None)
            return job_id, metadata

    # ------------------------------------------------------------------ #
    # Convenience helpers
    # ------------------------------------------------------------------ #
    def peek_next_job(self) -> Optional[tuple[str, dict]]:
        """Return the next job without removing it."""
        with self._lock:
            if not self._heap:
                return None
            _, _, job_id, metadata = self._heap[0]
            return job_id, metadata

    def add_normal(self, job_id: str, metadata: dict) -> None:
        self.add_job(job_id, metadata, priority=PRIORITY_NORMAL)

    def add_high(self, job_id: str, metadata: dict) -> None:
        self.add_job(job_id, metadata, priority=PRIORITY_HIGH)

    def add_critical(self, job_id: str, metadata: dict) -> None:
        self.add_job(job_id, metadata, priority=PRIORITY_CRITICAL)

    def remove_job(self, job_id: str) -> bool:
        """Remove a specific pending job. Returns True if it was found."""
        with self._lock:
            entry = self._by_id.pop(job_id, None)
            if entry is None:
                return False
            self._heap.remove(entry)
            heapq.heapify(self._heap)
            return True

    def reprioritize(self, job_id: str, priority: int) -> bool:
        """Change the priority of a pending job."""
        self._validate_priority(priority)
        with self._lock:
            entry = self._by_id.get(job_id)
            if entry is None:
                return False
            new_entry = (-priority, entry[1], entry[2], entry[3])
            self._heap.remove(entry)
            heapq.heapify(self._heap)
            heapq.heappush(self._heap, new_entry)
            self._by_id[job_id] = new_entry
            return True

    def drain(self) -> list[tuple[str, dict]]:
        """Return every pending job in execution order, emptying the queue."""
        with self._lock:
            jobs = [(job_id, metadata) for _, _, job_id, metadata in sorted(self._heap)]
            self._heap.clear()
            self._by_id.clear()
            return jobs

    def clear(self) -> None:
        with self._lock:
            self._heap.clear()
            self._by_id.clear()

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def is_empty(self) -> bool:
        return len(self) == 0

    def priority_counts(self) -> dict[int, int]:
        with self._lock:
            counts = {PRIORITY_NORMAL: 0, PRIORITY_HIGH: 0, PRIORITY_CRITICAL: 0}
            for entry in self._heap:
                counts[-entry[0]] += 1
            return counts

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._by_id

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_priority(priority: int) -> None:
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")
        if priority not in VALID_PRIORITIES:
            raise ValueError(
                f"priority must be one of {sorted(VALID_PRIORITIES)} "
                f"(0=Normal, 1=High, 2=Critical), got {priority}"
            )