"""A small composable job queue: Job + RetryPolicy + JobQueue."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, Optional, Tuple


@dataclass
class Job:
    id: str
    data: dict = field(default_factory=dict)
    priority: int = 0
    retries: int = 0

    def record_retries(self, attempts: int) -> None:
        """Store the number of attempts already spent on this job."""
        self.retries = max(0, attempts - 1)


class RetryPolicy:
    """Retry a callable on any exception, without sleeping."""

    def __init__(self, max_attempts: int = 4):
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
                # No sleep: back off purely by giving it another attempt.
                continue
        return False, attempts


class JobQueue:
    """Holds jobs by priority and processes them under a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None):
        self._policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: Deque[Job] = deque()

    @property
    def policy(self) -> RetryPolicy:
        return self._policy

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=dict(data), priority=priority))

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self._jobs:
            return None
        # `max` returns the first maximal element, so equal priorities stay FIFO.
        index = max(range(len(self._jobs)), key=lambda i: self._jobs[i].priority)
        job = self._jobs[index]
        del self._jobs[index]
        return job.id, job.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._find(job_id)
        if job is None:
            return False
        success, attempts = self._policy.run(processor, job.data)
        job.record_retries(attempts)
        return success

    def _find(self, job_id: str) -> Optional[Job]:
        for job in self._jobs:
            if job.id == job_id:
                return job
        return None