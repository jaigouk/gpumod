from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy that never actually sleeps."""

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
                continue
        return False, attempts


class JobQueue:
    def __init__(self, policy: Optional[RetryPolicy] = None) -> None:
        self.policy = policy if policy is not None else RetryPolicy()
        self.jobs: dict[str, Job] = {}

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self.jobs[job_id] = Job(id=job_id, data=data, priority=priority)

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.jobs:
            return None
        job = max(self.jobs.values(), key=lambda j: j.priority)
        return job.id, job.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self.jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.policy.run(processor, job.data)
        job.retries = attempts
        return success