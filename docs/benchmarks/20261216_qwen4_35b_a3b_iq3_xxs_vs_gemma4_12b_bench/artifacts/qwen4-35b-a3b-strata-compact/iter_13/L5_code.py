"""Composable job queue with retry-with-backoff, built on the standard library."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple


@dataclass
class Job:
    """A single unit of work.

    ``priority`` is ordered so that larger values run first; ``retries``
    records how many extra attempts a job has consumed.
    """

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Encapsulates calling an operation with bounded retries (no sleeping)."""

    def __init__(self, max_attempts: int = 4):
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        """Invoke ``fn(data)``, retrying on any exception.

        Returns ``(success, attempts_made)``. Backoff is computed but never
        slept, so tests and callers stay fast and deterministic.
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
        """Exponential backoff schedule; intentionally does not sleep."""
        self._delay = 2 ** (attempts - 1)


class JobQueue:
    """Priority queue of :class:`Job` objects, executed via a :class:`RetryPolicy`."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None):
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._heap: list[Tuple[int, int, Job]] = []
        self._seq = itertools.count()

    # ------------------------------------------------------------------ composition
    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    def set_retry_policy(self, policy: RetryPolicy) -> None:
        self._retry_policy = policy

    # ------------------------------------------------------------------ queue management
    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Enqueue a job. Later jobs with equal priority run first-out (FIFO)."""
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        heapq.heappush(self._heap, (-priority, next(self._seq), job))

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Pop and return the highest-priority job as ``(id, data)``.

        FIFO order is preserved within the same priority level.
        """
        while self._heap:
            _, _, job = heapq.heappop(self._heap)
            if self._jobs.pop(job.id, None) is job or self._jobs.get(job.id) is None:
                self._jobs.pop(job.id, None)
                return (job.id, job.data)
        return None

    def peek_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self._heap:
            return None
        _, _, job = self._heap[0]
        return (job.id, job.data)

    def remove_job(self, job_id: str) -> bool:
        if self._jobs.pop(job_id, None) is None:
            return False
        self._heap = [entry for entry in self._heap if entry[2].id != job_id]
        heapq.heapify(self._heap)
        return True

    def __len__(self) -> int:
        return len(self._jobs)

    def __bool__(self) -> bool:
        return bool(self._jobs)

    def is_empty(self) -> bool:
        return not self._jobs

    # ------------------------------------------------------------------ execution
    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor(data)`` for ``job_id`` using the composed RetryPolicy.

        Returns ``True`` if the job ultimately succeeded.
        """
        job = self._jobs.get(job_id)
        if job is None:
            return False

        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = attempts - 1
        self.remove_job(job_id)
        return success

    def process_next(self, processor: Callable) -> bool:
        """Convenience: process whatever the queue considers the next job."""
        nxt = self.get_next_job()
        if nxt is None:
            return False
        job_id, data = nxt
        return self._retry_policy.run(lambda _d: processor(data), data)[0]