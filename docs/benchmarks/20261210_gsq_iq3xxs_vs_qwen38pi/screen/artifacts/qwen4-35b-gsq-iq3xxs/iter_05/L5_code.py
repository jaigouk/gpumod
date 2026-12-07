"""Composable job queue: Job, RetryPolicy, JobQueue (standard library only)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, Optional, Tuple


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Encapsulates retry-with-backoff semantics without sleeping."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(0, int(max_attempts))

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
        """Call ``fn(data)`` retrying on any exception.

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
    """Orchestrates Jobs, delegating all retry logic to a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._order: Deque[str] = deque()

    def __len__(self) -> int:
        return len(self._order)

    @property
    def size(self) -> int:
        return len(self._order)

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Append a job; duplicates are replaced in place."""
        job = Job(id=job_id, data=data, priority=priority, retries=0)
        if job_id in self._jobs:
            self._order.remove(job_id)
            self._jobs[job_id] = job
        else:
            self._jobs[job_id] = job
            self._order.append(job_id)

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def get_next_job(self) -> Tuple[str, dict] | None:
        """Pop and return the highest-priority job's (id, data).

        FIFO order is preserved among jobs of equal priority.
        """
        if not self._order:
            return None

        best_index = 0
        best_priority = self._jobs[self._order[0]].priority
        for index, job_id in enumerate(self._order):
            priority = self._jobs[job_id].priority
            if priority > best_priority:
                best_priority = priority
                best_index = index

        job_id = self._order[best_index]
        del self._order[best_index]
        job = self._jobs.pop(job_id)
        return job.id, job.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor`` for ``job_id`` via the composed RetryPolicy."""
        job = self._jobs.get(job_id)
        if job is None:
            return False

        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = max(0, attempts - 1)
        return success

    def retry_job(self, job_id: str) -> None:
        """Put a previously popped/known job back at the tail of its priority tier."""
        job = self._jobs.get(job_id)
        if job is None or job_id in self._order:
            return
        self._order.append(job_id)