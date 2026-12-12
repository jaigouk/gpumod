"""A small, composable job queue built on the standard library only."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy (no real sleeping, counters only)."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(0, int(max_attempts))

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
        """Call ``fn(data)`, retrying on any exception.

        Returns ``(success, attempts_made)``.
        """
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                # backoff would go here; deliberately no sleep
                continue
        return False, attempts


class JobQueue:
    """Priority queue of :class:`Job` objects processed via a :class:`RetryPolicy`."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._heap: list[Tuple[int, int, str]] = []
        self._order: int = 0

    # -- queue management ---------------------------------------------------
    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
        heapq.heappush(self._heap, (-priority, self._order, job_id))
        self._order += 1

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Pop and return the highest-priority job's ``(id, data)``, FIFO within a priority."""
        while self._heap:
            _neg_priority, _seq, job_id = heapq.heappop(self._heap)
            job = self._jobs.pop(job_id, None)
            if job is not None:
                return job.id, job.data
        return None

    def peek_next_job(self) -> Optional[Tuple[str, dict]]:
        """Highest-priority job without removing it."""
        for _neg_priority, _seq, job_id in sorted(self._heap):
            job = self._jobs.get(job_id)
            if job is not None:
                return job.id, job.data
        return None

    # -- processing ---------------------------------------------------------
    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor`` for ``job_id`` under the composed retry policy."""
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = attempts
        return success

    def process_next(self, processor: Callable) -> Optional[bool]:
        """Dequeues the next job and processes it; ``None`` if the queue is empty."""
        nxt = self.get_next_job()
        if nxt is None:
            return None
        job_id, data = nxt
        return self._process_data(job_id, data, processor)

    def _process_data(self, job_id: str, data: dict, processor: Callable) -> bool:
        success, attempts = self.retry_policy.run(processor, data)
        self._jobs.setdefault(job_id, Job(id=job_id, data=data)).retries = attempts
        return success

    # -- inspection ---------------------------------------------------------
    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._jobs

    def jobs(self) -> list[Job]:
        """Jobs in dequeue order (highest priority first, FIFO within a priority)."""
        return [
            self._jobs[job_id]
            for _neg_priority, _seq, job_id in sorted(self._heap)
            if job_id in self._jobs
        ]