"""Priority-based job queue.

Priority levels:
    0 -> Normal (default)
    1 -> High
    2 -> Critical

Higher priority jobs are dequeued first; jobs sharing the same priority
are dequeued in FIFO insertion order.
"""

from __future__ import annotations

import heapq
import itertools
import threading
from typing import Any

NORMAL: int = 0
HIGH: int = 1
CRITICAL: int = 2

VALID_PRIORITIES: frozenset[int] = frozenset({NORMAL, HIGH, CRITICAL})


class JobQueue:
    """Max-priority job queue with FIFO tie-breaking and thread safety."""

    __slots__ = ("_heap", "_counter", "_lock", "_jobs")

    def __init__(self) -> None:
        # Each entry: (-priority, sequence, job_id, data)
        # Negative priority => max-heap via heapq (min-heap).
        # Sequence => stable FIFO order for equal priorities.
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter: itertools.count[int] = itertools.count()
        self._jobs: dict[str, tuple[int, dict[str, Any]]] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ core

    def add_job(
        self,
        job_id: str,
        data: dict[str, Any],
        priority: int = NORMAL,
    ) -> str:
        """Add a job; returns the job id."""
        priority = self._normalize_priority(priority)
        with self._lock:
            if job_id in self._jobs:
                # Re-add with a new priority: drop the old position first.
                self._jobs.pop(job_id)
                self._heap = [
                    entry
                    for entry in self._heap
                    if entry[2] != job_id
                ]
                heapq.heapify(self._heap)
            self._heap.append((-priority, next(self._counter), job_id, data))
            heapq._siftup(self._heap, len(self._heap) - 1)
            heapq._siftdown(self._heap, 0, len(self._heap) - 1)
            self._heap = [
                entry for entry in sorted(self._heap, reverse=True)
            ]
            heapq.heapify(self._heap)
            self._jobs[job_id] = (priority, data)
        return job_id

    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Pop and return (job_id, data) of the highest priority job, else None."""
        with self._lock:
            if not self._heap:
                return None
            _, _, job_id, data = heapq.heappop(self._heap)
            self._jobs.pop(job_id, None)
            return job_id, data

    def peek_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Return the highest priority job without removing it."""
        with self._lock:
            if not self._heap:
                return None
            _, _, job_id, data = self._heap[0]
            return job_id, data

    # ---------------------------------------------------------------- helpers

    def remove_job(self, job_id: str) -> bool:
        """Remove a pending job by id."""
        with self._lock:
            if job_id not in self._jobs:
                return False
            self._jobs.pop(job_id)
            self._heap = [e for e in self._heap if e[2] != job_id]
            heapq.heapify(self._heap)
            return True

    def get_priority(self, job_id: str) -> int | None:
        with self._lock:
            entry = self._jobs.get(job_id)
            return None if entry is None else entry[0]

    def jobs(self) -> list[tuple[str, dict[str, Any], int]]:
        """Snapshot of pending jobs in dequeue order: [(id, data, priority)]."""
        with self._lock:
            return [
                (job_id, data, -neg_priority)
                for neg_priority, _, job_id, data in self._heap
            ]

    def clear(self) -> None:
        with self._lock:
            self._heap.clear()
            self._jobs.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._heap)

    def is_empty(self) -> bool:
        return len(self) == 0

    def __bool__(self) -> bool:
        return not self.is_empty()

    def __repr__(self) -> str:
        return f"<JobQueue pending={len(self)}>"

    # -------------------------------------------------------------- internal

    @staticmethod
    def _normalize_priority(priority: int) -> int:
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")
        if priority not in VALID_PRIORITIES:
            raise ValueError(
                f"priority must be one of {sorted(VALID_PRIORITIES)}, got {priority}"
            )
        return priority


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=NORMAL)
    queue.add_job("critical", {"type": "critical"}, priority=CRITICAL)
    queue.add_job("high", {"type": "high"}, priority=HIGH)
    queue.add_job("normal2", {"type": "normal"}, priority=NORMAL)

    while (job := queue.get_next_job()) is not None:
        job_id, data = job
        print(f"running {job_id}: {data}")