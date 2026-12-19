"""Composable job queue: Job (data), RetryPolicy (attempts), JobQueue (orchestration)."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


@dataclass
class RetryPolicy:
    """Encapsulates retry-with-backoff semantics. No sleeping is performed."""

    max_attempts: int = 4

    def run(self, fn: Callable, data: Any) -> tuple[bool, int]:
        """Call fn(data), retrying on any exception until success or max_attempts.

        Returns (success, attempts_made).
        """
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
            except Exception:
                continue
            return True, attempts
        return False, attempts


@dataclass
class JobQueue:
    """Priority queue of Jobs, processed through a RetryPolicy."""

    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
    _jobs: dict = field(default_factory=dict, repr=False)
    _heap: list = field(default_factory=list, repr=False)
    _counter: int = field(default=0, repr=False)

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        # Max-heap by priority, FIFO within equal priority via sequence counter.
        heapq.heappush(self._heap, (-priority, self._counter, job_id))
        self._counter += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = attempts
        self.remove_job(job_id)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        while self._heap:
            neg_priority, _seq, job_id = heapq.heappop(self._heap)
            job = self._jobs.pop(job_id, None)
            if job is None:
                continue
            job.priority = -neg_priority
            return job.id, job.data
        return None

    def remove_job(self, job_id: str) -> None:
        """Drop a job from the queue (idempotent; heap entry lazily discarded)."""
        self._jobs.pop(job_id, None)

    def peek(self) -> Optional[Job]:
        """Highest-priority job without removing it."""
        while self._heap:
            _neg_priority, _seq, job_id = self._heap[0]
            job = self._jobs.get(job_id)
            if job is not None:
                return job
            heapq.heappop(self._heap)
        return None

    def size(self) -> int:
        return len(self._jobs)