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
    def __init__(self, retry_policy: RetryPolicy | None = None, max_attempts: int = 4):
        self.retry_policy = (
            retry_policy if retry_policy is not None else RetryPolicy(max_attempts)
        )
        self._jobs: list[Job] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for index, job in enumerate(self._jobs):
            if job.id == job_id:
                success, attempts = self.retry_policy.run(processor, job.data)
                job.retries = attempts
                self._jobs.pop(index)
                return success
        return False

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        best = self._jobs[0]
        for job in self._jobs[1:]:
            if job.priority > best.priority:
                best = job
        return best.id, best.data