"""Composable job queue: Job, RetryPolicy, JobQueue."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class Job:
    """A unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy (backoff is computed but never slept)."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max_attempts

    def backoff(self, attempt: int) -> float:
        """Exponential backoff duration in seconds for a given attempt number."""
        return 0.0 if attempt <= 0 else float(2 ** (attempt - 1)) / 100.0

    def run(self, fn: Callable, data) -> tuple:
        """Call fn(data), retrying on exception until success or attempts run out."""
        attempts = 0
        for attempt in range(1, max(0, self.max_attempts) + 1):
            attempts = attempt
            try:
                fn(data)
                return True, attempts
            except Exception:
                self.backoff(attempt)  # computed, intentionally not slept
        return False, attempts


class JobQueue:
    """Priority queue of Jobs processed through a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy or RetryPolicy()
        self._jobs: dict = {}
        self._heap: list = []
        self._counter = itertools.count()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id))

    def _pop_job(self, job_id: str) -> Optional[Job]:
        job = self._jobs.pop(job_id, None)
        self._heap = [entry for entry in self._heap if entry[2] != job_id]
        heapq.heapify(self._heap)
        return job

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = attempts
        self._pop_job(job_id)
        return success

    def get_next_job(self) -> Optional[tuple]:
        if not self._heap:
            return None
        _, _, job_id = self._heap[0]
        job = self._jobs.get(job_id)
        if job is None:
            self._pop_job(job_id)
            return self.get_next_job()
        return job.id, job.data

    def __len__(self) -> int:
        return len(self._jobs)

    @property
    def jobs(self) -> list:
        return [
            self._jobs[job_id]
            for _, _, job_id in sorted(self._heap)
            if job_id in self._jobs
        ]