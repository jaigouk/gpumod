"""A small, composable job queue with bounded retries and priorities."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A single unit of work handled by the queue."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retries a callable up to ``max_attempts`` times, without sleeping."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = int(max_attempts)

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
        """Call ``fn(data)`, retrying on any exception.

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
    """Priority queue of :class:`Job` objects, executed via a :class:`RetryPolicy`."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._heap: list[Tuple[int, int, str]] = []
        self._order = itertools.count()
        self.results: Dict[str, bool] = {}

    # ------------------------------------------------------------------ queue
    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs[job_id] = Job(id=job_id, data=data, priority=int(priority))
        heapq.heappush(self._heap, (-int(priority), next(self._order), job_id))

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Remove and return the highest-priority job's ``(id, data)``.

        Jobs with equal priority come out in insertion (FIFO) order.
        """
        while self._heap:
            _neg_priority, _seq, job_id = heapq.heappop(self._heap)
            job = self._jobs.get(job_id)
            if job is not None:
                return job.id, job.data
        return None

    def peek_next_job(self) -> Optional[Tuple[str, dict]]:
        """Highest-priority ``(id, data)`` without removing it."""
        for _neg_priority, _seq, job_id in sorted(self._heap):
            job = self._jobs.get(job_id)
            if job is not None:
                return job.id, job.data
        return None

    # --------------------------------------------------------------- running
    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"unknown job id: {job_id!r}")
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries += attempts
        self.results[job_id] = success
        return success

    def process_next(self, processor: Callable) -> Optional[bool]:
        """Pop the next job and run it; ``None`` when the queue is empty."""
        nxt = self.get_next_job()
        if nxt is None:
            return None
        return self.process_job(nxt[0], processor)

    # ----------------------------------------------------------------- helpers
    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)