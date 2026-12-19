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
    """Retry-with-backoff policy. Backoff is simulated (no sleeping)."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(0, max_attempts)

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
            except Exception:
                continue
            return True, attempts
        return False, attempts


class JobQueue:
    def __init__(self, policy: Optional[RetryPolicy] = None) -> None:
        self.policy = policy if policy is not None else RetryPolicy()
        self.jobs: list[Job] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self.jobs.append(Job(id=job_id, data=data, priority=priority))

    def _find(self, job_id: str) -> Optional[Job]:
        for job in self.jobs:
            if job.id == job_id:
                return job
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._find(job_id)
        if job is None:
            return False
        success, attempts = self.policy.run(processor, job.data)
        job.retries += max(0, attempts - 1)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.jobs:
            return None
        best = max(self.jobs, key=lambda j: j.priority)  # first max wins -> FIFO
        return best.id, best.data

    def __len__(self) -> int:
        return len(self.jobs)