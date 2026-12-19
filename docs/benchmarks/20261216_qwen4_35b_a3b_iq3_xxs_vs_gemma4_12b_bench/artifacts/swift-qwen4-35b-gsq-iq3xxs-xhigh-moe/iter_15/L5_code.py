"""Composable job queue: Job, RetryPolicy, JobQueue (standard library only)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy; retries immediately (no sleeping)."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(0, int(max_attempts))

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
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
    """Priority job queue (FIFO within equal priority) built on RetryPolicy."""

    def __init__(self, policy: Optional[RetryPolicy] = None) -> None:
        self.policy: RetryPolicy = policy if policy is not None else RetryPolicy()
        self.jobs: Dict[str, Job] = {}

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self.jobs[job_id] = Job(id=job_id, data=dict(data), priority=priority)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self.jobs.pop(job_id, None)
        if job is None:
            return False
        success, attempts = self.policy.run(processor, job.data)
        job.retries = max(0, attempts - 1)
        return success

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self.jobs:
            return None
        job = max(self.jobs.values(), key=lambda j: j.priority)
        return job.id, job.data