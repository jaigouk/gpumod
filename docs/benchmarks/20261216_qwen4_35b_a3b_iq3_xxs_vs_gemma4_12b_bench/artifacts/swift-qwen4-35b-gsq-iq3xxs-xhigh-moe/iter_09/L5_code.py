from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retries a callable with a fixed attempt budget (no sleeping)."""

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
    """Priority queue (FIFO within equal priority) that delegates retrying."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self._jobs: list[Job] = []
        self._retry_policy: RetryPolicy = retry_policy or RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = next((j for j in self._jobs if j.id == job_id), None)
        if job is None:
            raise KeyError(job_id)
        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = attempts
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        best = 0
        for i in range(1, len(self._jobs)):
            if self._jobs[i].priority > self._jobs[best].priority:
                best = i
        job = self._jobs.pop(best)
        return job.id, job.data