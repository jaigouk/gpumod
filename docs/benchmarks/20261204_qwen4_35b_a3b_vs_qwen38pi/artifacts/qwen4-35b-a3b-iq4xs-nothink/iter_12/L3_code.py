from __future__ import annotations

import heapq
import itertools
from typing import Any


class JobQueue:
    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = itertools.count()  # tie-breaker for FIFO within same priority

    def add_job(self, job_id: str, job_data: dict[str, Any], priority: int = 0) -> None:
        """Add a job with the given priority. Higher numbers = higher priority."""
        seq = next(self._counter)
        # Heap entries: (-priority, sequence_number, job_id, job_data)
        # Negative priority so max-priority pops first;
        # sequence number preserves FIFO for equal priorities.
        heapq.heappush(self._heap, (-priority, seq, job_id, job_data))

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest-priority (then oldest) job, or None if empty."""
        if not self._heap:
            return None
        _, _, job_id, job_data = heapq.heappop(self._heap)
        return (job_id, job_data)

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        _, _, job_id, job_data = self._heap[0]
        return (job_id, job_data)

    def __len__(self) -> int:
        return len(self._heap)

    @property
    def is_empty(self) -> bool:
        return len(self._heap) == 0