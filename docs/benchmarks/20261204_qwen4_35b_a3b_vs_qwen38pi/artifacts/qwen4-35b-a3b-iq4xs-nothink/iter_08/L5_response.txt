# solution.py
from __future__ import annotations

import collections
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
            attempts_made += 1
            try:
                fn(data)
                return True, attempts_made
            except Exception:
                if attempt == self.max_attempts:
                    break
        return False, attempts_made


class JobQueue:
    def __init__(self, retry_policy: RetryPolicy | None = None) -> None:
        self._jobs: dict[str, Job] = {}
        self._order: collections.deque[str] = collections.deque()
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        self._order.append(job_id)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts_made = self._retry_policy.run(processor, job.data)
        job.retries += attempts_made - 1
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        best_idx = None
        best_priority = None
        for idx, job_id in enumerate(self._order):
            job = self._jobs[job_id]
            if best_priority is None or job.priority > best_priority:
                best_priority = job.priority
                best_idx = idx
        if best_idx is None:
            return None
        job_id = self._order[best_idx]
        job = self._jobs.pop(job_id)
        self._order.remove(job_id)
        return (job.id, job.data)