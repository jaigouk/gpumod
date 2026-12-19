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

    Higher priority jobs are processed first; equal priority jobs keep FIFO order.
    """

    MIN_PRIORITY = 0
    MAX_PRIORITY = 2

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = itertools.count()
        self._size = 0
        # optional stats
        self.completed = 0
        self.failed = 0

    # ------------------------------------------------------------------ core

    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> None:
        """Enqueue a job with the given priority (0=normal, 1=high, 2=critical)."""
        if not isinstance(priority, int):
            raise TypeError("priority must be an int")
        if not (self.MIN_PRIORITY <= priority <= self.MAX_PRIORITY):
            raise ValueError(
                f"priority must be in [{self.MIN_PRIORITY}, {self.MAX_PRIORITY}], got {priority}"
            )
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id, payload))
        self._size += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest priority job as (job_id, payload), or None if empty."""
        if not self._heap:
            return None
        self._size -= 1
        _, _, job_id, payload = heapq.heappop(self._heap)
        return job_id, payload

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        return job_id, payload

    def mark_completed(self, job_id: str) -> None:
        self.completed += 1

    def mark_failed(self, job_id: str) -> None:
        self.failed += 1

    # ------------------------------------------------------------------ info

    def is_empty(self) -> bool:
        return self._size == 0

    def __len__(self) -> int:
        return self._size

    def __bool__(self) -> bool:
        return self._size > 0

    def priorities(self) -> list[int]:
        """Priorities of queued jobs, in processing order."""
        return [-item[0] for item in sorted(self._heap)]

    def clear(self) -> None:
        self._heap.clear()
        self._size = 0

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"JobQueue(size={self._size}, priorities={self.priorities()})"