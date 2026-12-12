from __future__ import annotations

import heapq
import itertools
from typing import Callable, Iterator


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0 -> Normal (default)
        1 -> High
        2 -> Critical

    Higher priority jobs are returned first; jobs sharing the same
    priority are returned in FIFO (insertion) order.
    """

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2

    def __init__(self) -> None:
        # heap entries: (-priority, seq, job_id, payload)
        self._heap: list[tuple[int, int, str, dict]] = []
        self._seq = itertools.count()

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> None:
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a str")
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dict")
        if priority < 0:
            raise ValueError("priority must be >= 0")

        heapq.heappush(self._heap, (-priority, next(self._seq), job_id, payload))

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return (job_id, payload) of the highest priority job."""
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        return job_id, payload

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return the highest priority job without removing it."""
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        return job_id, payload

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def process_next(self, handler: Callable[[str, dict], object]) -> object | None:
        job = self.get_next_job()
        if job is None:
            return None
        job_id, payload = job
        return handler(job_id, payload)

    def jobs(self) -> list[tuple[str, dict, int]]:
        """Snapshot of pending jobs in processing order: (job_id, payload, priority)."""
        return [
            (job_id, payload, -neg_priority)
            for neg_priority, _, job_id, payload in sorted(self._heap)
        ]

    def remove_job(self, job_id: str) -> bool:
        for entry in self._heap:
            if entry[2] == job_id:
                self._heap.remove(entry)
                heapq.heapify(self._heap)
                return True
        return False

    def clear(self) -> None:
        self._heap.clear()

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __iter__(self) -> Iterator[tuple[str, dict, int]]:
        return iter(self.jobs())

    def __repr__(self) -> str:  # pragma: no cover
        return f"JobQueue(size={len(self._heap)})"