"""Priority-based job scheduling queue."""

from __future__ import annotations

import heapq
import itertools
import threading
from dataclasses import dataclass, field
from typing import Any

PRIORITY_NORMAL = 0
PRIORITY_HIGH = 1
PRIORITY_CRITICAL = 2

VALID_PRIORITIES = (PRIORITY_NORMAL, PRIORITY_HIGH, PRIORITY_CRITICAL)


@dataclass(frozen=True)
class Job:
    job_id: str
    payload: dict
    priority: int
    seq: int


class JobQueue:
    """Max-heap priority queue with FIFO tie-breaking inside a priority level."""

    def __init__(self, jobs: list[tuple[str, dict]] | None = None) -> None:
        self._heap: list[Job] = []
        self._by_id: dict[str, Job] = {}
        self._counter = itertools.count()
        self._lock = threading.RLock()

        for job_id, payload in jobs or []:
            self.add_job(job_id, payload)

    # ------------------------------------------------------------------ write

    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> str:
        """Enqueue `job_id`. Higher priority runs first; equal priority is FIFO."""
        priority = int(priority)
        job = Job(job_id, dict(payload or {}), priority, next(self._counter))

        with self._lock:
            if job_id in self._by_id:
                raise ValueError(f"duplicate job id: {job_id!r}")
            heapq.heappush(self._heap, _ReversePriority(job))
            self._by_id[job_id] = job
        return job_id

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest priority job as (job_id, payload)."""
        with self._lock:
            if not self._heap:
                return None
            job = self._heapq_pop()
            del self._by_id[job.job_id]
            return job.job_id, job.payload

    def cancel_job(self, job_id: str) -> bool:
        """Remove a job by id. Returns True if it was still queued."""
        with self._lock:
            if job_id not in self._by_id:
                return False
            del self._by_id[job_id]
            self._heap = [j for j in self._heap if j.job.job_id != job_id]
            heapq.heapify(self._heap)
            return True

    # ------------------------------------------------------------------- read

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return the highest priority job without removing it."""
        with self._lock:
            if not self._heap:
                return None
            job = self._heap[0].job
            return job.job_id, job.payload

    def drain(self) -> list[tuple[str, dict]]:
        """Return all jobs in scheduling order (removes them)."""
        with self._lock:
            jobs = [self._heapq_pop() for _ in range(len(self._heap))]
            self._by_id.clear()
            return [(j.job_id, j.payload) for j in jobs]

    def jobs_by_priority(self, priority: int) -> list[str]:
        with self._lock:
            return [j.job.job_id for j in sorted(self._heap, key=lambda j: j.job.seq)
                    if j.job.priority == priority]

    def __len__(self) -> int:
        with self._lock:
            return len(self._heap)

    def __bool__(self) -> bool:
        with self._lock:
            return bool(self._heap)

    def __contains__(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._by_id

    def __repr__(self) -> str:
        with self._lock:
            return f"JobQueue(size={len(self._heap)})"

    # ---------------------------------------------------------------- private

    def _heapq_pop(self) -> Job:
        return heapq.heappop(self._heap).job


class _ReversePriority:
    """heapq is a min-heap; invert priority then use seq to keep FIFO order."""

    __slots__ = ("job",)

    def __init__(self, job: Job) -> None:
        self.job = job

    def __lt__(self, other: "_ReversePriority") -> bool:
        a, b = self.job, other.job
        if a.priority != b.priority:
            return a.priority > b.priority      # higher priority first
        return a.seq < b.seq                    # FIFO within a priority