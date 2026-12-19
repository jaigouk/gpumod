"""Composable job queue: Job, RetryPolicy, JobQueue."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Tuple


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict = field(default_factory=dict)
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy. Encapsulates all retry logic."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(1, max_attempts)

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
        """Call fn(data), retrying on any exception.

        Returns (success, attempts_made). No sleeping is performed.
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


class JobQueue:
    """Orchestrates Jobs, delegating retries to a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy or RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._heap: list[Tuple[int, int, str]] = []
        self._counter = 0
        self.results: dict[str, bool] = {}

    # -- construction ---------------------------------------------------
    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Enqueue a job. Equal priorities keep insertion (FIFO) order."""
        job = Job(id=job_id, data=dict(data), priority=priority)
        self._jobs[job_id] = job
        heapq.heappush(self._heap, (-priority, self._counter, job_id))
        self._counter += 1

    # -- execution ------------------------------------------------------
    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Process a job through the composed RetryPolicy."""
        job = self._jobs.get(job_id)
        if job is None:
            self.results[job_id] = False
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = max(0, attempts - 1)
        self.results[job_id] = success
        return success

    # -- selection ------------------------------------------------------
    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Pop the highest-priority job (FIFO within equal priority)."""
        while self._heap:
            _neg_priority, _seq, job_id = heapq.heappop(self._heap)
            job = self._jobs.pop(job_id, None)
            if job is not None:
                return job.id, job.data
        return None

    # -- introspection --------------------------------------------------
    def peek_next_job(self) -> Optional[Tuple[str, dict]]:
        """Look at the next job without removing it."""
        for _neg_priority, _seq, job_id in sorted(self._heap):
            job = self._jobs.get(job_id)
            if job is not None:
                return job.id, job.data
        return None

    def size(self) -> int:
        return len(self._jobs)

    def is_empty(self) -> bool:
        return not self._jobs

    def pending_ids(self) -> list[str]:
        return [job_id for _p, _s, job_id in sorted(self._heap)]