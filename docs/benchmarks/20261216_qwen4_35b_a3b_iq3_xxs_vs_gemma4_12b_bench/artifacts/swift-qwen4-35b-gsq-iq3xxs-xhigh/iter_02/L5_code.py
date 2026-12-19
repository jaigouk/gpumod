"""Job queue refactored into three composable classes: Job, RetryPolicy, JobQueue."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Any, Callable, Optional

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy: attempts fn(data) up to max_attempts times.

    No sleeping is performed; backoff scheduling is implicit in the attempt count.
    """

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(1, int(max_attempts))

    def run(self, fn: Callable, data: Any) -> tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                if attempts >= self.max_attempts:
                    break
        return False, attempts


class JobQueue:
    """Priority queue of Jobs that delegates all retry behaviour to a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self._policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._heap: list[tuple[int, int, str]] = []
        self._order = itertools.count()

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._policy

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
        heapq.heappush(self._heap, (-priority, next(self._order), job_id))

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self._policy.run(processor, job.data)
        job.retries = attempts
        if success:
            self._jobs.pop(job_id, None)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        while self._heap:
            job_id = self._heap[0][2]
            job = self._jobs.get(job_id)
            if job is None:
                heapq.heappop(self._heap)
                continue
            return job.id, job.data
        return None