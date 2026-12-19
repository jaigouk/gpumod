from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Job:
    job_id: str
    data: dict[str, Any]
    priority: int = 0
    sequence: int = 0

    @property
    def sort_key(self) -> tuple[int, int]:
        # Higher priority first, FIFO within equal priority.
        return (-self.priority, self.sequence)


class JobQueue:
    """Priority job queue: higher priority first, FIFO among equal priorities."""

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2

    def __init__(self) -> None:
        self._heap: list[Job] = []
        self._index: dict[str, Job] = {}
        self._counter: int = 0

    # ------------------------------------------------------------------ write

    def add_job(self, job_id: str, data: dict[str, Any], priority: int = 0) -> None:
        """Queue `job_id` with payload `data` at `priority` (0 normal, 1 high, 2 critical)."""
        if job_id in self._index:
            raise ValueError(f"Duplicate job_id: {job_id!r}")
        job = Job(job_id=job_id, data=data, priority=priority, sequence=self._counter)
        self._counter += 1
        self._index[job_id] = job
        heapq.heappush(self._heap, job)

    # ------------------------------------------------------------------- read

    def get_next_job(self) -> tuple[str, dict] | None:
        """Pop and return the highest-priority job as (job_id, data), or None if empty."""
        return self._pop_next()

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return the highest-priority job without removing it."""
        if not self._heap:
            return None
        job = self._heap[0]
        return job.job_id, job.data

    def _pop_next(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        job = heapq.heappop(self._heap)
        if job is not self._index.get(job.job_id):
            return self._pop_next()  # skip stale entries
        del self._index[job.job_id]
        return job.job_id, job.data

    def complete_job(self, job_id: str) -> bool:
        """Mark a job finished; returns True if it was still queued."""
        job = self._index.pop(job_id, None)
        if job is None:
            return False
        self._heap.remove(job)
        heapq.heapify(self._heap)
        return True

    # ------------------------------------------------------------- inspection

    def __len__(self) -> int:
        return len(self._index)

    def is_empty(self) -> bool:
        return not self._index

    def peek_all(self) -> list[tuple[str, dict]]:
        """All jobs in processing order (does not modify the queue)."""
        return [(j.job_id, j.data) for j in sorted(self._index.values(), key=lambda j: j.sort_key)]

    def __repr__(self) -> str:
        return f"JobQueue(size={len(self)})"