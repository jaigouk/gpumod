from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Tuple, Optional


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0
    order: int = field(default=0, compare=False)


class RetryPolicy:
    """Retry-with-backoff policy. Does not actually sleep."""

    def __init__(self, max_attempts: int = 4):
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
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
    def __init__(self, policy: Optional[RetryPolicy] = None):
        self.policy = policy if policy is not None else RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._counter += 1
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority, order=self._counter)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.policy.run(processor, job.data)
        job.retries = attempts - 1 if not success else 0
        del self._jobs[job_id]
        return success

    def get_next_job(self) -> Tuple[str, dict] | None:
        if not self._jobs:
            return None
        job = max(
            self._jobs.values(),
            key=lambda j: (j.priority, -j.order),
        )
        del self._jobs[job.id]
        return job.id, job.data