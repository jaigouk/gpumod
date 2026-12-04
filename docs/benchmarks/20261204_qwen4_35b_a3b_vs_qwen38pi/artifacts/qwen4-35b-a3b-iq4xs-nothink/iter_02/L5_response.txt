# solution.py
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
        while attempts_made < self.max_attempts:
            attempts_made += 1
            try:
                fn(data)
                return True, attempts_made
            except Exception:
                continue
        return False, attempts_made


class JobQueue:
    def __init__(self, retry_policy: RetryPolicy | None = None) -> None:
        self._jobs: dict[str, Job] = {}
        self._order: deque[str] = deque()
        self._retry_policy = retry_policy or RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        self._order.append(job_id)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts_made = self._retry_policy.run(processor, job.data)
        job.retries += attempts_made
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        best_index: int | None = None
        best_priority: int | None = None
        for idx, jid in enumerate(self._order):
            job = self._jobs[jid]
            if best_index is None or job.priority > best_priority:  # type: ignore[operator]
                best_index = idx
                best_priority = job.priority
        if best_index is None:
            return None
        jid = self._order[best_index]
        self._order.remove(jid)
        job = self._jobs.pop(jid)
        return (job.id, job.data)