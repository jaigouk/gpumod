"""Priority-based job scheduling queue."""

from __future__ import annotations

import heapq
import itertools
from typing import Any, Optional

# Priority levels
NORMAL = 0
HIGH = 1
CRITICAL = 2

VALID_PRIORITIES: tuple[int, ...] = (NORMAL, HIGH, CRITICAL)


class InvalidPriorityError(ValueError):
    """Raised when an unsupported priority level is supplied."""


class JobQueue:
    """Queue of jobs scheduled by priority.

    Higher priority jobs are dequeued first. Jobs sharing the same
    priority are served in FIFO (insertion) order.
    """

    __slots__ = ("_heap", "_counter", "_by_id")

    def __init__(self) -> None:
        # Each entry: (-priority, seq, job_id, payload)
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = itertools.count()
        self._by_id: dict[str, dict] = {}

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: dict, priority: int = 0) -> str:
        """Add a job to the queue.

        :param job_id: unique identifier for the job
        :param data: arbitrary payload associated with the job
        :param priority: 0 = normal (default), 1 = high, 2 = critical
        :return: the job_id that was enqueued
        """
        if not isinstance(job_id, str):
            raise TypeError(f"job_id must be a str, got {type(job_id).__name__}")
        if not isinstance(data, dict):
            raise TypeError(f"data must be a dict, got {type(data).__name__}")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")
        if priority not in VALID_PRIORITIES:
            raise InvalidPriorityError(
                f"priority must be one of {VALID_PRIORITIES}, got {priority!r}"
            )
        if job_id in self._by_id:
            raise ValueError(f"duplicate job_id: {job_id!r}")

        entry = (-priority, next(self._counter), job_id, data)
        heapq.heappush(self._heap, entry)
        self._by_id[job_id] = data
        return job_id

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        """Remove and return the highest priority job as ``(job_id, data)``.

        Returns ``None`` when the queue is empty.
        """
        while self._heap:
            _neg_priority, _seq, job_id, data = heapq.heappop(self._heap)
            self._by_id.pop(job_id, None)
            return job_id, data
        return None

    # Convenience wrapper: process without removing (peek semantics handled
    # separately in ``peek_next_job``).
    def process_next_job(self) -> Optional[tuple[str, dict]]:
        """Alias for :meth:`get_next_job`."""
        return self.get_next_job()

    def peek_next_job(self) -> Optional[tuple[str, dict]]:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        _neg_priority, _seq, job_id, data = self._heap[0]
        return job_id, data

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def remove_job(self, job_id: str) -> Optional[dict]:
        """Remove a specific job by id; returns its data or ``None``."""
        if job_id not in self._by_id:
            return None
        data = self._by_id.pop(job_id)
        self._heap = [e for e in self._heap if e[2] != job_id]
        heapq.heapify(self._heap)
        return data

    def has_job(self, job_id: str) -> bool:
        return job_id in self._by_id

    def clear(self) -> None:
        self._heap.clear()
        self._by_id.clear()

    @property
    def jobs(self) -> list[tuple[str, dict]]:
        """All jobs in scheduling order (non-destructive)."""
        return [(e[2], e[3]) for e in sorted(self._heap)]

    def size(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return not self._heap

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._by_id

    def __iter__(self):
        return iter(self.jobs)

    def __repr__(self) -> str:  # pragma: no cover
        return f"JobQueue(size={self.size()})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal2", {"type": "normal"})
    queue.add_job("critical2", {"type": "critical"}, priority=2)

    while (job := queue.get_next_job()) is not None:
        print(job)