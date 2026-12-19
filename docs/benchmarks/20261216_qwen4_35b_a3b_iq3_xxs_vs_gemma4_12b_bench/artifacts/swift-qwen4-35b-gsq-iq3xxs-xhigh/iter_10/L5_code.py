"""A small, composable job queue with retry-with-backoff support."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count
from typing import Callable, Dict, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: Dict
    priority: int = 0
    retries: int = 0


@dataclass
class RetryPolicy:
    """Retries a callable up to ``max_attempts`` times, without sleeping."""

    max_attempts: int = 4

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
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
    """Priority queue of :class:`Job` objects, processed via a :class:`RetryPolicy`."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self._jobs: Dict[str, Job] = {}
        self._order = count()
        self._sequence: Dict[str, int] = {}
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
        self._sequence[job_id] = next(self._order)

    def remove_job(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)
        self._sequence.pop(job_id, None)

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self._jobs:
            return None
        job_id = min(self._jobs, key=lambda k: (-self._jobs[k].priority, self._sequence[k]))
        job = self._jobs[job_id]
        return job.id, job.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = attempts - 1
        if success:
            self.remove_job(job_id)
        return success