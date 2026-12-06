from __future__ import annotations

import heapq
import itertools
from typing import Any


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0 -> Normal (default)
        1 -> High
        2 -> Critical

    Higher priority jobs are returned first; jobs of equal priority are
    returned in FIFO (insertion) order.
    """

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2

    def __init__(self) -> None:
        # Each entry: (-priority, sequence, job_id, payload)
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()
        self._index: dict[str, tuple[int, int, str, dict[str, Any]]] = {}

    # ------------------------------------------------------------------ add
    def add_job(self, job_id: str, payload: dict[str, Any], priority: int = 0) -> None:
        """Add a job to the queue with an optional priority (default 0)."""
        if not isinstance(job_id, str):
            raise TypeError(f"job_id must be a str, got {type(job_id).__name__}")
        if not isinstance(payload, dict):
            raise TypeError(f"payload must be a dict, got {type(payload).__name__}")
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")

        entry = (-priority, next(self._counter), job_id, payload)
        heapq.heappush(self._heap, entry)
        self._index[job_id] = entry

    def add_jobs(self, jobs: list[tuple[str, dict[str, Any]]], priority: int = 0) -> None:
        """Convenience helper: add many jobs at the same priority."""
        for job_id, payload in jobs:
            self.add_job(job_id, payload, priority=priority)

    # ------------------------------------------------------------------ read
    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Remove and return the highest-priority job as (job_id, payload).

        Returns None when the queue is empty.
        """
        if not self._heap:
            return None

        entry = heapq.heappop(self._heap)
        job_id = entry[2]
        # Guard against stale entries left by cancel_job().
        current = self._index.get(job_id)
        while current is not None and current[1] != entry[1]:
            heapq.heappop(self._heap)
            current = self._index.pop(job_id, None)
            if not self._heap and current is None:
                return None
            if not self._heap:
                return None
            entry = heapq.heappop(self._heap)
            job_id = entry[2]
            current = self._index.get(job_id)

        self._index.pop(job_id, None)
        return job_id, entry[3]

    def peek(self) -> tuple[str, dict[str, Any]] | None:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        entry = self._heap[0]
        return entry[2], entry[3]

    def peek_priority(self) -> int | None:
        """Return the priority of the next job, or None if empty."""
        if not self._heap:
            return None
        return -self._heap[0][0]

    # ---------------------------------------------------------------- remove
    def cancel_job(self, job_id: str) -> bool:
        """Remove a job from the queue. Returns True if it was found."""
        if job_id not in self._index:
            return False
        del self._index[job_id]
        self._heap = [e for e in self._heap if e[2] != job_id]
        heapq.heapify(self._heap)
        return True

    def clear(self) -> None:
        """Drop all pending jobs."""
        self._heap.clear()
        self._index.clear()

    # ----------------------------------------------------------------- info
    def jobs_by_priority(self, priority: int) -> list[str]:
        """Job ids waiting at a given priority, in FIFO order."""
        return [
            e[2]
            for e in sorted(self._heap, key=lambda x: x[1])
            if -e[0] == priority and e[2] in self._index
        ]

    def size(self) -> int:
        return len(self._index)

    def __len__(self) -> int:
        return self.size()

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __iter__(self):
        """Iterate over (job_id, payload) in scheduling order (non-destructive)."""
        for e in sorted(self._heap, key=lambda x: (x[0], x[1])):
            if e[2] in self._index:
                yield e[2], e[3]

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(size={self.size()})"

    # ----------------------------------------------------------------- run
    def process_all(self, handler) -> list[Any]:
        """Drain the queue in priority order, calling handler(job_id, payload)."""
        results = []
        job = self.get_next_job()
        while job is not None:
            job_id, payload = job
            results.append(handler(job_id, payload))
            job = self.get_next_job()
        return results