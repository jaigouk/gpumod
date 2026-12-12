"""A small, composable job queue with retry/backoff support."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Tuple


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retries a callable until it succeeds or attempts are exhausted.

    No sleeping is performed; attempts are immediate.
    """

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
        """Call ``fn(data)`, retrying on any exception.

        Returns ``(success, attempts_made)`` where ``attempts_made`` counts
        every invocation, successful or not.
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
    """Priority job queue (FIFO within a priority) using a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy or RetryPolicy()
        self._jobs: list[Job] = []
        self._counter = itertools.count()
        self._heap: list[tuple[int, int, Job]] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Enqueue a job. Ties on priority are broken FIFO."""
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs.append(job)
        heapq.heappush(self._heap, (-priority, next(self._counter), job))

    def _pop_highest(self) -> Optional[Job]:
        while self._heap:
            _neg_priority, _seq, job = heapq.heappop(self._heap)
            if job in self._jobs:
                return job
        return None

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Remove and return the highest-priority job as ``(id, data)``."""
        job = self._pop_highest()
        if job is None:
            return None
        return job.id, job.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor(job.data)`` for ``job_id`` under the retry policy."""
        job = self._find(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = attempts
        if not success:
            self._remove(job)
        return success

    def _find(self, job_id: str) -> Optional[Job]:
        for job in self._jobs:
            if job.id == job_id:
                return job
        return None

    def _remove(self, job: Job) -> None:
        if job in self._jobs:
            self._jobs.remove(job)

    def __len__(self) -> int:
        return len(self._jobs)