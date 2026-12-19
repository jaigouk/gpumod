from __future__ import annotations

import heapq
import itertools
from typing import Any


class QueueFullError(RuntimeError):
    """Raised when adding a job to a full queue."""


class InvalidPriorityError(ValueError):
    """Raised when an out-of-range priority is supplied."""


class JobQueue:
    """Priority job queue: higher priority first, FIFO within a priority.

    Priority levels:
        0 -> Normal (default)
        1 -> High
        2 -> Critical
    """

    MIN_PRIORITY = 0
    MAX_PRIORITY = 2

    def __init__(self, maxsize: int | None = None) -> None:
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()
        self._maxsize = maxsize

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_priority(priority: int) -> int:
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError("priority must be an int")
        if priority < JobQueue.MIN_PRIORITY or priority > JobQueue.MAX_PRIORITY:
            raise InvalidPriorityError(
                f"priority must be between {JobQueue.MIN_PRIORITY} "
                f"and {JobQueue.MAX_PRIORITY}, got {priority}"
            )
        return priority

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: dict[str, Any], priority: int = 0) -> None:
        """Enqueue a job. Higher priority jobs are processed first."""
        priority = self._validate_priority(priority)
        if self._maxsize is not None and len(self._heap) >= self._maxsize:
            raise QueueFullError("job queue is full")
        # Negated priority + monotonic counter preserves FIFO within a level.
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id, data))

    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Remove and return the highest-priority job, or None if empty."""
        if not self._heap:
            return None
        _, _, job_id, data = heapq.heappop(self._heap)
        return job_id, data

    def peek_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Return the highest-priority job without removing it."""
        if not self._heap:
            return None
        _, _, job_id, data = self._heap[0]
        return job_id, data

    def all_jobs(self) -> list[tuple[str, dict[str, Any], int]]:
        """Jobs in processing order as (job_id, data, priority)."""
        return [
            (job_id, data, -neg)
            for neg, _, job_id, data in sorted(self._heap, key=lambda j: (j[0], j[1]))
        ]

    def clear(self) -> None:
        self._heap.clear()

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __repr__(self) -> str:
        return f"JobQueue(size={len(self._heap)})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)

    while (job := queue.get_next_job()) is not None:
        print(job)