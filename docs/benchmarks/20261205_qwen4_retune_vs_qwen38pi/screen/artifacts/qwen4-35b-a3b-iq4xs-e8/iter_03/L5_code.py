"""A small, composable job queue: Job + RetryPolicy + JobQueue (stdlib only)."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A unit of work carried through the queue."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0

    def record_retry(self, attempts: int = 1) -> int:
        """Register `attempts` extra tries and return the new retry total."""
        self.retries += max(0, attempts)
        return self.retries


class RetryPolicy:
    """Retry-with-backoff policy; attempts are counted, never slept on."""

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        """Call `fn(data)` up to `max_attempts` times.

        Returns (success, attempts_made).
        """
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
            except Exception:
                if attempts >= self.max_attempts:
                    return False, attempts
                continue
            return True, attempts
        return False, attempts

    def delay_for(self, attempt: int) -> float:
        """Backoff that *would* be slept (returned, never slept)."""
        return float(2 ** max(0, attempt - 1))

    def __repr__(self) -> str:
        return f"RetryPolicy(max_attempts={self.max_attempts!r})"


class JobQueue:
    """Priority queue of Jobs; highest priority first, FIFO within a priority."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self._policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._heap: list[Tuple[int, int, Job]] = []
        self._counter = itertools.count()
        self._by_id: dict[str, Job] = {}

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._policy

    @retry_policy.setter
    def retry_policy(self, policy: RetryPolicy) -> None:
        if not isinstance(policy, RetryPolicy):
            raise TypeError("retry_policy must be a RetryPolicy")
        self._policy = policy

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Enqueue (or replace) a job under `job_id`."""
        if job_id in self._by_id:
            self.remove_job(job_id)
        job = Job(id=job_id, data=data, priority=priority)
        self._by_id[job_id] = job
        heapq.heappush(self._heap, (-priority, next(self._counter), job))

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Pop and return the highest-priority job as (id, data), else None."""
        while self._heap:
            _neg_priority, _seq, job = heapq.heappop(self._heap)
            if self._by_id.get(job.id) is job:
                del self._by_id[job.id]
                return job.id, job.data
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run `processor` on the job's data through the RetryPolicy."""
        job = self._by_id.get(job_id)
        if job is None:
            return False
        success, attempts = self._policy.run(processor, job.data)
        job.record_retry(attempts - 1)
        return success

    def remove_job(self, job_id: str) -> Optional[Job]:
        """Drop a pending job by id, returning it if it was present."""
        job = self._by_id.pop(job_id, None)
        if job is None:
            return None
        self._heap = [entry for entry in self._heap if entry[2].id != job_id]
        heapq.heapify(self._heap)
        return job

    def peek_next_job(self) -> Optional[Job]:
        """Look at the next job without removing it."""
        if not self._heap:
            return None
        return self._heap[0][2]

    def __len__(self) -> int:
        return len(self._by_id)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._by_id

    def __repr__(self) -> str:
        return f"JobQueue(size={len(self._by_id)!r}, policy={self._policy!r})"