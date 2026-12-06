"""A small, composable job queue built on the standard library only."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Tuple


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict = field(default_factory=dict)
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy (no real sleeping is performed)."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(0, int(max_attempts))

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
        """Call ``fn(data)``, retrying on any exception.

        Returns ``(success, attempts_made)``.
        """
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
    """Priority queue (FIFO within equal priority) of :class:`Job` objects."""

    def __init__(
        self,
        retry_policy: Optional[RetryPolicy] = None,
        max_attempts: int = 4,
    ) -> None:
        self._jobs: list[Job] = []
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy(max_attempts)

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Append a job to the queue."""
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def _find(self, job_id: str) -> Optional[Job]:
        for job in self._jobs:
            if job.id == job_id:
                return job
        return None

    def _select_next(self) -> Optional[Job]:
        if not self._jobs:
            return None
        return max(self._jobs, key=lambda job: job.priority)

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Dequeue and return ``(id, data)`` of the highest-priority job."""
        job = self._select_next()
        if job is None:
            return None
        self._jobs.remove(job)
        return job.id, job.data

    def peek_next_job(self) -> Optional[Tuple[str, dict]]:
        """Return the next job without removing it."""
        job = self._select_next()
        if job is None:
            return None
        return job.id, job.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor`` for the job via the composed :class:`RetryPolicy`."""
        job = self._find(job_id)
        if job is None:
            return False
        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = attempts - 1 if attempts else 0
        if success:
            self._jobs.remove(job)
        return success

    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        return self._find(str(job_id)) is not None