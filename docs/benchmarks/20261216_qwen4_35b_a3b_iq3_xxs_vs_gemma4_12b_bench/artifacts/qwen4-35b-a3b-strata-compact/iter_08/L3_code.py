from __future__ import annotations

import heapq
import itertools
from typing import Optional


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0 -> Normal (default)
        1 -> High
        2 -> Critical

    Higher priority jobs are processed first; jobs with equal priority
    are processed in FIFO order.
    """

    MAX_PRIORITY = 2

    def __init__(self) -> None:
        self._counter = itertools.count()
        # Each entry: (-priority, insertion_order, job_id, payload)
        self._heap: list[tuple[int, int, str, dict]] = []

    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> None:
        """Add a job with the given priority (default 0)."""
        if not isinstance(priority, int):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")
        if priority < 0 or priority > self.MAX_PRIORITY:
            raise ValueError(
                f"priority must be between 0 and {self.MAX_PRIORITY}, got {priority}"
            )

        entry = (-priority, next(self._counter), job_id, payload)
        heapq.heappush(self._heap, entry)

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        """Remove and return the highest priority job as (job_id, payload).

        Returns None if the queue is empty.
        """
        if not self._heap:
            return None

        _, _, job_id, payload = heapq.heappop(self._heap)
        return job_id, payload

    def peek_next_job(self) -> Optional[tuple[str, dict]]:
        """Return the next job without removing it."""
        if not self._heap:
            return None

        _, _, job_id, payload = self._heap[0]
        return job_id, payload

    def process_next(self, handler=None) -> Optional[dict]:
        """Pop the next job and (optionally) run it through a handler."""
        job = self.get_next_job()
        if job is None:
            return None

        job_id, payload = job
        if handler is None:
            return payload
        return handler(job_id, payload)

    def drain(self, handler=None) -> list:
        """Process all jobs in priority order."""
        results = []
        while True:
            job = self.get_next_job()
            if job is None:
                break
            job_id, payload = job
            results.append(payload if handler is None else handler(job_id, payload))
        return results

    def __len__(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return not self._heap

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __repr__(self) -> str:
        return f"JobQueue(size={len(self._heap)})"