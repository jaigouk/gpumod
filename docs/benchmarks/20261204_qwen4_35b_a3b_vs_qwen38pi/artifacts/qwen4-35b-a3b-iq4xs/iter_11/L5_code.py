from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy that wraps a single call attempt sequence."""

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.max_attempts = max_attempts

    def backoff(self, attempt: int) -> float:
        """Exponential backoff duration for a given attempt (1-indexed).

        Returned for bookkeeping/inspection purposes only; `run` never sleeps.
        """
        return float(2 ** max(0, attempt - 1))

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                continue
        return False, attempts


class JobQueue:
    """Priority queue of jobs, processed through a composed RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._heap: list[tuple[int, int, str]] = []
        self._counter = itertools.count()

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if job_id in self._jobs:
            raise KeyError(f"duplicate job id: {job_id!r}")
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id))

    def get_next_job(self) -> tuple[str, dict] | None:
        while self._heap:
            _, _, job_id = heapq.heappop(self._heap)
            job = self._jobs.get(job_id)
            if job is None:
                continue
            return job.id, job.data
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"unknown job id: {job_id!r}")

        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = attempts - 1 if success else attempts
        if not success:
            self._jobs.pop(job_id, None)
        return success