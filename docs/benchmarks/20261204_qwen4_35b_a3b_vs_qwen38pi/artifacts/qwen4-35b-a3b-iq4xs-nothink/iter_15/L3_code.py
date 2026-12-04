from __future__ import annotations

import heapq
import itertools
from typing import Any


class JobQueue:
    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = itertools.count()  # tie-breaker for FIFO within same priority

    def add_job(self, job_id: str, data: dict[str, Any], *, priority: int = 0) -> None:
        """Add a job with an optional priority (higher number = higher priority).

        Jobs with the same priority are processed in FIFO order.
        """
        seq = next(self._counter)
        # Negate priority so that heapq (min-heap) pops highest priority first.
        # Use seq to maintain insertion order for equal priorities.
        heapq.heappush(self._heap, (-priority, seq, job_id, data))

    def get_next_job(self) -> tuple[str, dict] | None:
        """Return the (job_id, data) of the highest-priority job, or None if empty."""
        if not self._heap:
            return None
        _, _, job_id, data = heapq.heappop(self._heap)
        return job_id, data

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)