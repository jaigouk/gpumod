from __future__ import annotations

import heapq
import itertools
from typing import Any, Iterable


class JobQueue:
    """Priority job queue: higher priority first, FIFO within the same priority."""

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2

    def __init__(self, jobs: Iterable[tuple[str, dict]] | None = None) -> None:
        self._counter = itertools.count()          # tie-breaker -> FIFO within a priority
        self._heap: list[tuple[int, int, str, dict]] = []
        for job_id, data in (jobs or ()):
            self.add_job(job_id, data)

    # ------------------------------------------------------------------ core

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Enqueue a job. Higher `priority` wins; equal priorities stay FIFO."""
        heapq.heappush(self._heap, (-int(priority), next(self._counter), job_id, data))

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest-priority job as (job_id, data), else None."""
        if not self._heap:
            return None
        _, _, job_id, data = heapq.heappop(self._heap)
        return job_id, data

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        _, _, job_id, data = self._heap[0]
        return job_id, data

    # -------------------------------------------------------------- helpers

    def __len__(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return not self._heap

    def clear(self) -> None:
        self._heap.clear()

    def process_all(self, handler: Any) -> list[tuple[str, dict]]:
        """Drain the queue through `handler(job_id, data)` in priority order."""
        results = []
        while not self.is_empty():
            job_id, data = self.get_next_job()
            results.append(handler(job_id, data))
        return results

    def __repr__(self) -> str:
        return f"<JobQueue pending={len(self)}>"