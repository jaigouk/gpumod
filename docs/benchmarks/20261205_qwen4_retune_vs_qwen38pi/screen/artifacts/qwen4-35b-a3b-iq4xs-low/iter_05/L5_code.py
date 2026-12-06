"""Composable job queue: Job, RetryPolicy, JobQueue."""

from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy (no actual sleeping performed)."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                # backoff is simulated by counting attempts only
                continue
        return False, attempts


class JobQueue:
    """Orchestrates Jobs using a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self._jobs: list[Job] = []
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def _find(self, job_id: str) -> Optional[Job]:
        for job in self._jobs:
            if job.id == job_id:
                return job
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._find(job_id)
        if job is None:
            return False
        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = attempts - 1
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # highest priority first, FIFO within the same priority
        best = max(range(len(self._jobs)),
                   key=lambda i: (self._jobs[i].priority, -i))
        job = self._jobs[best]
        return job.id, job.data