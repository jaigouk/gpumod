from __future__ import annotations

import heapq
import itertools
from typing import Optional, Tuple


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0 -> Normal   (default)
        1 -> High
        2 -> Critical

    Jobs are served in descending priority order; jobs that share the same
    priority are served in FIFO (insertion) order.
    """

    NORMAL: int = 0
    HIGH: int = 1
    CRITICAL: int = 2

    # entry layout: (-priority, sequence, job_id, data)
    _Entry = Tuple[int, int, str, dict]

    def __init__(self) -> None:
        self._heap: list[JobQueue._Entry] = []
        self._counter: itertools.CountIterator = itertools.count()
        self._cancelled: set[str] = set()
        self._count: int = 0

    # ------------------------------------------------------------------ #
    # core API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: dict, priority: int = JobQueue.NORMAL) -> None:
        """Enqueue a job with an optional priority (higher value == more important)."""
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")
        if job_id in self._cancelled:
            raise ValueError(f"job {job_id!r} is cancelled and cannot be re-added")

        entry = (-priority, next(self._counter), job_id, data)
        heapq.heappush(self._heap, entry)
        self._count += 1

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Remove and return the highest-priority job as (job_id, data).

        Returns None when the queue is empty.
        """
        while self._heap:
            _, _, job_id, data = heapq.heappop(self._heap)
            if job_id in self._cancelled:
                self._cancelled.discard(job_id)
                self._count -= 1
                continue
            self._count -= 1
            return job_id, data
        return None

    def peek_next_job(self) -> Optional[Tuple[str, dict]]:
        """Return the highest-priority job without removing it."""
        for _, _, job_id, data in sorted(self._heap, key=lambda e: (e[0], e[1])):
            if job_id not in self._cancelled:
                return job_id, data
        return None

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def jobs(self) -> list[Tuple[str, dict]]:
        """Pending jobs in the exact order they would be processed."""
        return [
            (job_id, data)
            for _, _, job_id, data in sorted(self._heap, key=lambda e: (e[0], e[1]))
            if job_id not in self._cancelled
        ]

    def remove_job(self, job_id: str) -> bool:
        """Cancel a pending job. Returns True if it was pending."""
        if self.peek_job_id(job_id) is None:
            return False
        self._cancelled.add(job_id)
        self._count -= 1
        return True

    def peek_job_id(self, job_id: str) -> Optional[str]:
        """Confirm a job is pending (not yet served and not cancelled)."""
        for _, _, pending_id, _ in self._heap:
            if pending_id == job_id and pending_id not in self._cancelled:
                return pending_id
        return None

    def __len__(self) -> int:
        return self._count

    def is_empty(self) -> bool:
        return self._count == 0

    def clear(self) -> None:
        self._heap.clear()
        self._cancelled.clear()
        self._count = 0

    def __repr__(self) -> str:
        return f"{type(self).__name__}(pending={self._count})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal-2", {"type": "normal"})

    while (job := queue.get_next_job()) is not None:
        print(job[0], job[1]["type"])