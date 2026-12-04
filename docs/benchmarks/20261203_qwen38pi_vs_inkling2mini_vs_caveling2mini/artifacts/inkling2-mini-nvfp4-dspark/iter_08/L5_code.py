from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    def __init__(self, max_attempts: int = 4):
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
    def __init__(self, retry_policy: RetryPolicy | None = None):
        self.retry_policy = retry_policy or RetryPolicy()
        self._jobs = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = next((current for current in self._jobs if current.id == job_id), None)
        if job is None:
            return False

        success, attempts_made = self.retry_policy.run(processor, job.data)
        job.retries += attempts_made
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None

        highest_priority = max(job.priority for job in self._jobs)
        for job in self._jobs:
            if job.priority == highest_priority:
                return job.id, job.data
        return None