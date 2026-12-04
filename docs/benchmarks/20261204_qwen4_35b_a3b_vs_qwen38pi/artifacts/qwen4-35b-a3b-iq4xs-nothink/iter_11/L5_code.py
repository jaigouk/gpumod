from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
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
        attempts_made = 0
        for attempt in range(1, self.max_attempts + 1):
            attempts_made = attempt
            try:
                fn(data)
                return (True, attempts_made)
            except Exception:
                continue
        return (False, attempts_made)


class JobQueue:
    def __init__(self, retry_policy: RetryPolicy | None = None) -> None:
        self._jobs: dict[str, Job] = {}
        self._order: deque[str] = deque()
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if job_id in self._jobs:
            raise ValueError(f"Job with id '{job_id}' already exists")
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
        self._order.append(job_id)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"Job with id '{job_id}' not found")
        job = self._jobs[job_id]
        success, attempts_made = self._retry_policy.run(processor, job.data)
        job.retries += attempts_made
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        best_idx = None
        for idx, job_id in enumerate(self._order):
            if job_id not in self._jobs:
                continue
            if best_idx is None or self._jobs[job_id].priority > self._jobs[self._order[best_idx]].priority:
                best_idx = idx
        if best_idx is None:
            return None
        job_id = self._order[best_idx]
        job = self._jobs.pop(job_id)
        self._order.remove(job_id)
        return (job.id, job.data)