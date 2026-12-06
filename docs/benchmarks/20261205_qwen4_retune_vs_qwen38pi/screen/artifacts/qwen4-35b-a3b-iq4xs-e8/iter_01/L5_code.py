"""A small, composable job queue built on retries with backoff."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A unit of work with a priority and a retry counter."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retries a callable up to ``max_attempts`` times.

    Backoff is conceptual only: no sleeping happens, so retries stay fast and
    deterministic for testing.
    """

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max_attempts

    def backoff(self, attempt: int) -> float:
        """Delay that *would* precede the next retry (never slept)."""
        return float(2 ** max(attempt - 1, 0))

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
        """Call ``fn(data)``, retrying on any exception.

        Returns ``(success, attempts_made)``.
        """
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
    """Priority queue of :class:`Job` objects processed via a :class:`RetryPolicy`."""

    def __init__(self, policy: Optional[RetryPolicy] = None) -> None:
        self.policy = policy if policy is not None else RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._counter = itertools.count()
        self._order: Dict[str, int] = {}

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Add or replace a job, recording arrival order for FIFO ties."""
        job = self._jobs.get(job_id)
        if job is None:
            self._order[job_id] = next(self._counter)
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Peek at the highest-priority job, FIFO within equal priority."""
        job = self._next_job()
        return None if job is None else (job.id, job.data)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor`` on the job's data, delegating retries to the policy."""
        job = self._jobs.get(job_id)
        if job is None:
            return False

        def attempt(data: Any) -> Any:
            try:
                return processor(data)
            except Exception:
                job.retries += 1
                raise

        success, _attempts = self.policy.run(attempt, job.data)
        if success:
            self._jobs.pop(job_id, None)
            self._order.pop(job_id, None)
        return success

    def remove_job(self, job_id: str) -> None:
        """Discard a job without processing it."""
        self._jobs.pop(job_id, None)
        self._order.pop(job_id, None)

    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs

    def _next_job(self) -> Optional[Job]:
        if not self._jobs:
            return None
        return min(
            self._jobs.values(),
            key=lambda job: (-job.priority, self._order[job.id]),
        )