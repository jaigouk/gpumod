from __future__ import annotations

import heapq
import itertools
from typing import Any, Optional

PRIORITY_NAMES = {0: "Normal", 1: "High", 2: "Critical"}


class JobQueue:
    """Priority-based job queue.

    Higher priority values are processed first.
    Jobs with equal priority are processed in FIFO order.
    """

    def __init__(self, max_priority: int = 2) -> None:
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()  # tie-breaker -> FIFO among equal priorities
        self._max_priority = max_priority
        self._total_added = 0
        self._total_processed = 0

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, payload: dict[str, Any], priority: int = 0) -> None:
        """Add a job to the queue.

        priority: 0 = Normal, 1 = High, 2 = Critical (higher wins).
        """
        if not isinstance(priority, int):
            raise TypeError(f"priority must be an int, got {type(priority).__name__}")
        priority = max(0, min(priority, self._max_priority))

        entry = (
            -priority,                     # highest priority first
            next(self._counter),          # insertion order (FIFO for ties)
            job_id,
            payload,
        )
        heapq.heappush(self._heap, entry)
        self._total_added += 1

    def get_next_job(self) -> Optional[tuple[str, dict[str, Any]]]:
        """Remove and return the (job_id, payload) of the highest priority job.

        Returns None when the queue is empty.
        """
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        self._total_processed += 1
        return job_id, payload

    # ------------------------------------------------------------------ #
    # Convenience helpers
    # ------------------------------------------------------------------ #
    def peek_next_job(self) -> Optional[tuple[str, dict[str, Any]]]:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        return job_id, payload

    def peek_priority(self) -> Optional[int]:
        if not self._heap:
            return None
        return -self._heap[0][0]

    def process_jobs(self, handler) -> list[Any]:
        """Drain the queue in priority order, passing each payload to handler."""
        results = []
        while True:
            job = self.get_next_job()
            if job is None:
                break
            job_id, payload = job
            results.append(handler(job_id, payload))
        return results

    def clear(self) -> None:
        self._heap.clear()

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    @property
    def total_added(self) -> int:
        return self._total_added

    @property
    def total_processed(self) -> int:
        return self._total_processed

    def __repr__(self) -> str:
        return f"<JobQueue size={len(self)} total_added={self._total_added}>"