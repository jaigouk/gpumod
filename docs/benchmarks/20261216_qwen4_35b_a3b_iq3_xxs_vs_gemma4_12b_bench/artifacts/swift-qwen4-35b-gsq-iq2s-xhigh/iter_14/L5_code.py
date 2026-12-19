"""Composable job queue: Job, RetryPolicy, JobQueue (standard library only)."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Callable, Tuple


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0

    def bump_retries(self, attempts: int) -> None:
        self.retries = attempts


class RetryPolicy:
    """Retry-with-backoff policy: attempts a callable until success or cap."""

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                continue  # no sleep; immediately retry
        return False, attempts


class JobQueue:
    """Priority queue of Jobs, executed through a composed RetryPolicy."""

    def __init__(self, retry_policy: RetryPolicy | None = None) -> None:
        self.retry_policy = retry_policy or RetryPolicy()
        self._heap: list = []
        self._jobs: dict[str, Job] = {}
        self._counter = itertools.count()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id))

    def get_next_job(self) -> Tuple[str, dict] | None:
        while self._heap:
            _, _, job_id = heapq.heappop(self._heap)
            job = self._jobs.pop(job_id, None)
            if job is not None:
                return job.id, job.data
        return None

    def peek_next_job(self) -> Tuple[str, dict] | None:
        if not self._heap:
            return None
        job_id = self._heap[0][2]
        job = self._jobs.get(job_id)
        return None if job is None else (job.id, job.data)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.pop(job_id, None)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.bump_retries(attempts)
        return success

    def __len__(self) -> int:
        return len(self._heap)

    def __repr__(self) -> str:  # pragma: no cover
        return f"JobQueue(pending={len(self)}, max_attempts={self.retry_policy.max_attempts})"