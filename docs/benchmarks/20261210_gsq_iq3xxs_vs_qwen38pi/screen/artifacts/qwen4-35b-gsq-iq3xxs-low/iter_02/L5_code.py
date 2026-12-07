"""A small, composable job queue built on the standard library only."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Callable, Tuple


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy (no sleeping)."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        """Call ``fn(data)``, retrying on any exception.

        Returns ``(success, attempts_made)``.
        """
        attempts = 0
        for attempt in range(1, self.max_attempts + 1):
            attempts = attempt
            try:
                fn(data)
                return True, attempts
            except Exception:
                # Backoff would normally happen here; intentionally not sleeping.
                continue
        return False, attempts


class JobQueue:
    """Orchestrates :class:`Job` objects using a :class:`RetryPolicy`."""

    def __init__(self, policy: RetryPolicy | None = None) -> None:
        self._policy = policy if policy is not None else RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._heap: list[tuple[int, int, str]] = []
        self._counter = itertools.count()

    @property
    def policy(self) -> RetryPolicy:
        return self._policy

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id))

    def get_job(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def get_next_job(self) -> Tuple[str, dict] | None:
        """Return the highest-priority job's (id, data); FIFO within a priority.

        The job is removed from the queue.
        """
        while self._heap:
            _neg_priority, _seq, job_id = heapq.heappop(self._heap)
            job = self._jobs.pop(job_id, None)
            if job is not None:
                return job.id, job.data
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor`` on the job's data via the composed RetryPolicy."""
        job = self._jobs.get(job_id)
        if job is None:
            return False

        success, attempts = self._policy.run(processor, job.data)
        job.retries += attempts

        if success:
            self._jobs.pop(job_id, None)
        return success

    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs