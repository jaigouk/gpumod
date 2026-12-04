from __future__ import annotations

import itertools
from typing import Any


class JobQueue:
    def __init__(self) -> None:
        self._jobs: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()

    def add_job(self, job_id: str, data: dict[str, Any], *, priority: int = 0) -> None:
        """Add a job with optional priority (higher number = higher priority)."""
        if not isinstance(priority, int):
            raise TypeError("priority must be an integer")
        seq = next(self._counter)
        # Negative priority so heapq (min-heap) pops highest priority first.
        # The monotonic counter guarantees FIFO ordering for equal priorities.
        self._jobs.append((-priority, seq, job_id, data))

    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Return and remove the highest-priority job, or None if empty."""
        if not self._jobs:
            return None
        # Use heapq for O(log n) extraction; fall back to a simple scan.
        import heapq

        if len(self._jobs) > 1:
            heapq.heapify(self._jobs)
        neg_pri, seq, job_id, data = heapq.heappop(self._jobs)
        return (job_id, data)

    def __len__(self) -> int:
        return len(self._jobs)

    def __bool__(self) -> bool:
        return bool(self._jobs)