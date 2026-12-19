from __future__ import annotations

import heapq
import itertools
from typing import Any, Optional


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0 - Normal (default)
        1 - High
        2 - Critical

    Higher priority jobs are popped first; jobs sharing the same priority
    are returned in FIFO order.
    """

    PRIORITIES = (0, 1, 2)
    PRIORITY_NAMES = {0: "normal", 1: "high", 2: "critical"}

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = itertools.count()
        self._size = 0

    # ------------------------------------------------------------------ #
    # Enqueue
    # ------------------------------------------------------------------ #
    def add_job(
        self,
        job_id: str,
        data: Optional[dict] = None,
        priority: int = 0,
    ) -> None:
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a str")
        if priority not in self.PRIORITIES:
            raise ValueError(f"priority must be one of {self.PRIORITIES}, got {priority!r}")

        entry = (-priority, next(self._counter), job_id, dict(data or {}))
        heapq.heappush(self._heap, entry)
        self._size += 1

    # ------------------------------------------------------------------ #
    # Dequeue
    # ------------------------------------------------------------------ #
    def peek_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._heap:
            return None
        _, _, job_id, data = self._heap[0]
        return job_id, dict(data)

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        """Remove and return the highest-priority job as (job_id, data)."""
        if not self._heap:
            return None
        _, _, job_id, data = heapq.heappop(self._heap)
        self._size -= 1
        return job_id, data

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    def __len__(self) -> int:
        return self._size

    def __bool__(self) -> bool:
        return self._size > 0

    @property
    def is_empty(self) -> bool:
        return self._size == 0

    def ordered_jobs(self) -> list[tuple[str, dict]]:
        """All jobs in processing order without removing them."""
        return [(job_id, dict(data)) for _, _, job_id, data in sorted(self._heap)]

    def process_all(self, handler) -> list[Any]:
        """Drain the queue in priority order, applying `handler(job_id, data)`."""
        results = []
        while not self.is_empty:
            job_id, data = self.get_next_job()
            results.append(handler(job_id, data))
        return results