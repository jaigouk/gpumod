"""Composable job queue: Job, RetryPolicy, JobQueue (standard library only)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple


@dataclass
class Job:
    """A unit of work held by the queue."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy: attempts fn(data) up to max_attempts times."""

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        """Call fn(data), retrying on any exception. No sleeping."""
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                pass
        return False, attempts


class JobQueue:
    """Holds Jobs and processes them through a composed RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self._jobs: dict[str, Job] = {}
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    def __len__(self) -> int:
        return len(self._jobs)

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = attempts
        return success

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Highest priority first; FIFO within the same priority."""
        if not self._jobs:
            return None
        best = sorted(self._jobs.values(), key=lambda job: -job.priority)[0]
        return best.id, best.data