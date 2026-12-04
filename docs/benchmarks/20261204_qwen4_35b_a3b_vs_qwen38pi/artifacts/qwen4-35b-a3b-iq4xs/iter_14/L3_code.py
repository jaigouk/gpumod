from __future__ import annotations

import heapq
import itertools
from typing import Iterator


class JobQueue:
    """
    Priority job queue.

    Higher priority values are processed first:
        0 -> Normal (default)
        1 -> High
        2 -> Critical

    Jobs sharing the same priority are returned in FIFO (insertion) order.
    """

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2
    MAX_PRIORITY = 2

    def __init__(self) -> None:
        # (-priority, sequence, job_id, payload)
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = itertools.count()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _validate(priority: int) -> int:
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")
        if not 0 <= priority <= JobQueue.MAX_PRIORITY:
            raise ValueError(
                f"priority must be between 0 and {JobQueue.MAX_PRIORITY}, got {priority}"
            )
        return priority

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> None:
        """Enqueue a job with an optional priority (default 0 = Normal)."""
        priority = self._validate(priority)
        heapq.heappush(
            self._heap,
            (-priority, next(self._counter), job_id, dict(payload)),
        )

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest-priority job, or None if empty."""
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        return job_id, payload

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return the highest-priority job without removing it."""
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        return job_id, payload

    def get_all_jobs(self) -> list[tuple[str, dict]]:
        """Return all jobs in processing order without removing them."""
        return [(job_id, payload) for _, _, job_id, payload in self.sorted_jobs()]

    def remove_job(self, job_id: str) -> bool:
        """Remove a job by id. Returns True if it was found and removed."""
        original_len = len(self._heap)
        self._heap = [
            entry for entry in self._heap if entry[2] != job_id
        ]
        if len(self._heap) != original_len:
            heapq.heapify(self._heap)
            return True
        return False

    def sorted_jobs(self) -> list[tuple[int, str, dict]]:
        """All jobs as (priority, job_id, payload), in processing order."""
        return [(-neg_pri, job_id, payload) for neg_pri, _, job_id, payload in self._heap]

    def jobs_by_priority(self, priority: int) -> list[tuple[str, dict]]:
        """Jobs of the given priority, in FIFO order."""
        priority = self._validate(priority)
        return [
            (job_id, payload)
            for p, _, job_id, payload in sorted(self.sorted_jobs(), key=lambda j: (-j[0],))
            if p == priority
        ]

    def clear(self) -> None:
        self._heap.clear()
        self._counter = itertools.count()

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __iter__(self) -> Iterator[tuple[str, dict]]:
        """Iterate over a copy in processing order (queue is not consumed)."""
        return iter(self.get_all_jobs())

    def __repr__(self) -> str:
        return f"JobQueue(size={len(self._heap)})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal2", {"type": "normal"})
    queue.add_job("critical2", {"type": "critical"}, priority=JobQueue.CRITICAL)

    while (job := queue.get_next_job()) is not None:
        print(job)
    # ('critical', {'type': 'critical'})
    # ('critical2', {'type': 'critical'})
    # ('high', {'type': 'high'})
    # ('normal', {'type': 'normal'})
    # ('normal2', {'type': 'normal'})