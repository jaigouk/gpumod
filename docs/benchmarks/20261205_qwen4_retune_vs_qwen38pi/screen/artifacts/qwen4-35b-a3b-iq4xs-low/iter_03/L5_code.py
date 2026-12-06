from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Optional, Tuple


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry a callable with (fast, non-blocking) backoff attempts."""

    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max(1, int(max_attempts))

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        attempts = 0
        for attempts in range(1, self.max_attempts + 1):
            try:
                fn(data)
                return True, attempts
            except Exception:
                if attempts >= self.max_attempts:
                    return False, attempts
        return False, attempts


class JobQueue:
    def __init__(self, retry_policy: Optional[RetryPolicy] = None):
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._order: Deque[str] = deque()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if job_id in self._jobs:
            raise KeyError(f"duplicate job id: {job_id}")
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
        self._order.append(job_id)

    def _select_next(self) -> Optional[Job]:
        best = None
        for job_id in self._order:
            job = self._jobs.get(job_id)
            if job is None:
                continue
            if best is None or job.priority > best.priority:
                best = job
        return best

    def get_next_job(self) -> Tuple[str, dict] | None:
        job = self._select_next()
        if job is None:
            return None
        return job.id, job.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"unknown job id: {job_id}")
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = max(0, attempts - 1)
        if success:
            self._jobs.pop(job_id, None)
            if job_id in self._order:
                self._order.remove(job_id)
        return success