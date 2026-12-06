"""A small, composable job queue built on the standard library only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy. No sleeping is performed."""

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        """Call ``fn(data)`` up to ``max_attempts`` times.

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
    """Priority queue of :class:`Job` objects executed via a :class:`RetryPolicy`."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._pending: List[Job] = []

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        self._pending.append(job)

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Dequeue and return ``(id, data)`` of the highest-priority job.

        Jobs with equal priority are returned in FIFO order.
        """
        job = self._select_next()
        if job is None:
            return None
        return job.id, job.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor`` for the given job, delegating retries to the policy."""
        job = self._jobs.get(job_id)
        if job is None:
            return False

        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = max(0, attempts - 1)

        self._pending = [j for j in self._pending if j.id != job_id]
        return success

    def peek_next_job(self) -> Optional[Job]:
        """Return the next job without dequeuing it."""
        return self._select_next()

    def __len__(self) -> int:
        return len(self._pending)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs

    def _select_next(self) -> Optional[Job]:
        best_index: Optional[int] = None
        best_priority: Optional[int] = None
        for index, job in enumerate(self._pending):
            if best_priority is None or job.priority > best_priority:
                best_priority = job.priority
                best_index = index
        if best_index is None:
            return None
        return self._pending.pop(best_index)