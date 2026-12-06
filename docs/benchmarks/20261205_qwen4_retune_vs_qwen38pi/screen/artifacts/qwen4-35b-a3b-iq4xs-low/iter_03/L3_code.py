from __future__ import annotations

import heapq
import itertools
from typing import Any


class JobQueue:
    """Priority-based job scheduling queue.

    Priority levels:
        0: Normal (default)
        1: High
        2: Critical
    Higher priority jobs are processed first; jobs with equal priority
    are processed in FIFO order.
    """

    def __init__(self) -> None:
        # Each entry: (-priority, sequence, job_id, job_data)
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()
        self._size = 0

    def add_job(self, job_id: str, job_data: dict[str, Any], priority: int = 0) -> None:
        """Add a job to the queue with the given priority."""
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError("priority must be an integer")
        heapq.heappush(
            self._heap,
            (-priority, next(self._counter), job_id, job_data),
        )
        self._size += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest priority job, or None if empty."""
        if not self._heap:
            return None
        _, _, job_id, job_data = heapq.heappop(self._heap)
        self._size -= 1
        return job_id, job_data

    def peek(self) -> tuple[str, dict] | None:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        _, _, job_id, job_data = self._heap[0]
        return job_id, job_data

    def __len__(self) -> int:
        return self._size

    @property
    def is_empty(self) -> bool:
        return self._size == 0

    def clear(self) -> None:
        self._heap.clear()
        self._size = 0