from dataclasses import dataclass, field
from typing import Callable
from collections import deque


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
        attempts_made = 0
        while attempts_made < self.max_attempts:
            attempts_made += 1
            try:
                fn(data)
                return (True, attempts_made)
            except Exception:
                continue
        return (False, attempts_made)


class JobQueue:
    def __init__(self, retry_policy: RetryPolicy | None = None):
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._order: dict[str, int] = {}
        self._counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        self._order[job_id] = self._counter
        self._counter += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts_made = self.retry_policy.run(processor, job.data)
        job.retries = attempts_made - 1 if attempts_made > 0 else 0
        if success:
            del self._jobs[job_id]
            self._order.pop(job_id, None)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        next_job = min(
            self._jobs.values(),
            key=lambda job: (-job.priority, self._order.get(job.id, 0)),
        )
        return (next_job.id, next_job.data)