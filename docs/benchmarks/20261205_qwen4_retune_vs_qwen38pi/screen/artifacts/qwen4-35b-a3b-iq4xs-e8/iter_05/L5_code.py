"""A small, composable job queue built on the standard library only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A single unit of work tracked by the queue."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Runs a callable, retrying on failure until it succeeds or attempts run out."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(0, int(max_attempts))

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
        """Call ``fn(data)``, retrying on any exception. No sleeping is performed.

        Returns ``(success, attempts_made)``.
        """
        attempts = 0
        for _ in range(self.max_attempts):
            attempts += 1
            try:
                fn(data)
            except Exception:
                continue
            return True, attempts
        return False, attempts


class JobQueue:
    """Stores jobs ordered by priority (FIFO within a priority) and processes
    them through an injected :class:`RetryPolicy`."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self._jobs: List[Job] = []
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    @property
    def jobs(self) -> List[Job]:
        return list(self._jobs)

    def __len__(self) -> int:
        return len(self._jobs)

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Peek at the highest-priority job (earliest added first among ties)."""
        job = self._highest_priority_job()
        return None if job is None else (job.id, job.data)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Process the job with the given id, delegating retries to RetryPolicy."""
        job = self._find(job_id)
        if job is None:
            return False

        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = max(0, attempts - 1)
        self._jobs.remove(job)
        return success

    def _find(self, job_id: str) -> Optional[Job]:
        for job in self._jobs:
            if job.id == job_id:
                return job
        return None

    def _highest_priority_job(self) -> Optional[Job]:
        best: Optional[Job] = None
        for job in self._jobs:
            if best is None or job.priority > best.priority:
                best = job
        return best