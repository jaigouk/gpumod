"""A composable job queue built from three small classes."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Job:
    """A unit of work moving through the queue."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff behaviour, isolated from queue bookkeeping."""

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        """Invoke `fn(data)`, retrying on any exception.

        Returns `(success, attempts_made)`. Backoff is simulated, not slept.
        """
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                self._backoff(attempts)
        return False, attempts

    def _backoff(self, attempts: int) -> None:
        # Exponential backoff, recorded but never slept on.
        self.backoff = 2 ** (attempts - 1)


class JobQueue:
    """Priority queue of Jobs, delegating execution to a RetryPolicy."""

    def __init__(self, retry_policy: RetryPolicy | None = None) -> None:
        self._retry_policy = retry_policy or RetryPolicy()
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = itertools.count()
        self._index: dict[str, str] = {}

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Enqueue a job. Higher `priority` runs first; ties break FIFO."""
        job = Job(id=job_id, data=data, priority=priority)
        self._index[job.id] = job.id
        heapq.heappush(self._heap, (-job.priority, next(self._counter), job.id, job.data))

    def get_next_job(self) -> tuple[str, dict] | None:
        """Pop and return the `(id, data)` of the next job, or None if empty."""
        if not self._heap:
            return None
        _, _, job_id, data = heapq.heappop(self._heap)
        self._index.pop(job_id, None)
        return job_id, data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run `processor` on the named job's data through the RetryPolicy."""
        _, _, _, data = self._locate(job_id)
        success, attempts = self._retry_policy.run(processor, data)
        return success

    def _locate(self, job_id: str):
        for entry in self._heap:
            if entry[2] == job_id:
                return entry
        raise KeyError(f"job not found: {job_id}")

    def __len__(self) -> int:
        return len(self._heap)

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._index