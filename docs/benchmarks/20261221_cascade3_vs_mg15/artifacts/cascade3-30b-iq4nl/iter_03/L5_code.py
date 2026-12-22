from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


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
        self._retry_policy = retry_policy or RetryPolicy()
        self._jobs: dict[str, Job] = {}

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if job_id in self._jobs:
            raise ValueError(f"Job '{job_id}' already exists")
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority, retries=0)

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        max_priority = max(job.priority for job in self._jobs.values())
        for job_id, job in self._jobs.items():
            if job.priority == max_priority:
                return job_id, job.data
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries += max(0, attempts - 1)
        del self._jobs[job_id]
        return success