"""A tiny composable job queue: Job + RetryPolicy + JobQueue."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A unit of work held by :class:`JobQueue`."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retries a callable until it succeeds or ``max_attempts`` is hit."""

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        """Call ``fn(data)``, retrying on any exception. No sleeping.

        Returns ``(success, attempts_made)``.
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


class JobQueue:
    """Priority queue (FIFO within equal priority) built on :class:`RetryPolicy`."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._order = itertools.count()
        self._heap: List[Tuple[int, int, str]] = []

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    @property
    def jobs(self) -> List[Job]:
        return list(self._jobs.values())

    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
        heapq.heappush(self._heap, (-priority, next(self._order), job_id))

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Pop and return the highest-priority job's ``(id, data)``."""
        while self._heap:
            _, _, job_id = heapq.heappop(self._heap)
            job = self._jobs.pop(job_id, None)
            if job is not None:
                return job.id, job.data
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"unknown job id: {job_id!r}")
        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = max(0, attempts - 1)
        return success

    def process_next(self, processor: Callable) -> bool:
        """Convenience: dequeue the next job and process it."""
        popped = self.get_next_job()
        if popped is None:
            return False
        job_id, _data = popped
        if job_id not in self._jobs:
            # Job was already dequeued by get_next_job; process it directly.
            job = Job(id=job_id, data=_data)
            self._jobs[job_id] = job
            success, attempts = self._retry_policy.run(processor, job.data)
            job.retries = max(0, attempts - 1)
            del self._jobs[job_id]
            return success
        return self.process_job(job_id, processor)

    def clear(self) -> None:
        self._jobs.clear()
        self._heap.clear()

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(pending={len(self._jobs)}, "
            f"max_attempts={self._retry_policy.max_attempts})"
        )