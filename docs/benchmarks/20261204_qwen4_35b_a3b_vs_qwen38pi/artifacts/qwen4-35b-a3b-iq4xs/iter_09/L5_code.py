from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Tuple


@dataclass
class Job:
    """A single unit of work handled by the queue."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retries a callable until it succeeds or the attempt budget is exhausted."""

    def __init__(self, max_attempts: int = 4) -> None:
        try:
            max_attempts = int(max_attempts)
        except (TypeError, ValueError):
            max_attempts = 1
        self.max_attempts: int = max_attempts if max_attempts > 0 else 1

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
        """Call ``fn(data)``, retrying on any exception.

        Returns ``(success, attempts_made)``. No sleeping is performed.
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
    """Priority job queue that delegates all retrying to a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self._retry_policy: RetryPolicy = retry_policy or RetryPolicy()
        self._jobs: dict = {}
        self._completed: set = set()
        self._counter = itertools.count()
        self._order: dict = {}

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    @retry_policy.setter
    def retry_policy(self, policy: RetryPolicy) -> None:
        self._retry_policy = policy or RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=int(priority), retries=0)
        self._jobs[job_id] = job
        self._order[job_id] = next(self._counter)
        self._completed.discard(job_id)

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def _pending(self) -> list:
        return [job for job_id, job in self._jobs.items() if job_id not in self._completed]

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Highest priority pending job, FIFO within the same priority."""
        best = None
        best_priority = None
        best_order = None
        for job in self._pending():
            order = self._order.get(job.id, 0)
            if (
                best is None
                or job.priority > best_priority
                or (job.priority == best_priority and order < best_order)
            ):
                best, best_priority, best_order = job, job.priority, order
        if best is None:
            return None
        return best.id, best.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = max(0, attempts - 1)
        if success:
            self._completed.add(job_id)
        return success

    def __len__(self) -> int:
        return len(self._pending())

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs and job_id not in self._completed

    def __repr__(self) -> str:
        return f"JobQueue(pending={len(self._pending())}, completed={len(self._completed)})"