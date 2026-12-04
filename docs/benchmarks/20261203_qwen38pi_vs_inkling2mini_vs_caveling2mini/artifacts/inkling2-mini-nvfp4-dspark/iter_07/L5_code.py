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
    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        attempts = 0
        for _ in range(self.max_attempts):
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                continue
        return False, attempts


class JobQueue:
    def __init__(self, retry_policy: RetryPolicy | None = None) -> None:
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: list[Job] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        highest_priority = max(job.priority for job in self._jobs)
        for job in self._jobs:
            if job.priority == highest_priority:
                return job.id, job.data
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for index, job in enumerate(self._jobs):
            if job.id != job_id:
                continue
            success, attempts_made = self.retry_policy.run(processor, job.data)
            if attempts_made:
                job.retries += attempts_made - 1
            if success:
                del self._jobs[index]
            return success
        return False