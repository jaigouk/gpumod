"""A small, composable job queue with retry-with-backoff support."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A unit of work with a priority and a retry counter."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Encapsulates retry-with-backoff behaviour (backoff is not slept)."""

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts

    def backoff(self, attempt: int) -> float:
        """Exponential backoff for a 1-based attempt number."""
        return 0.0 if attempt <= 1 else float(2 ** (attempt - 1))

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
        """Call ``fn(data)`, retrying on exceptions until success or exhaustion.

        Returns ``(success, attempts_made)``. No sleeping occurs.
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
    """Priority queue of :class:`Job` objects, processed via a :class:`RetryPolicy`."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy or RetryPolicy()
        self._heap: list[Tuple[int, int, Job]] = []
        self._order = itertools.count()
        self._ids: dict[str, Job] = {}

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Enqueue a job; FIFO ordering is preserved within equal priorities."""
        job = Job(id=job_id, data=data, priority=priority)
        self._ids[job_id] = job
        heapq.heappush(self._heap, (-priority, next(self._order), job))

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Peek at the highest-priority job (FIFO within a priority) without removing it."""
        if not self._heap:
            return None
        job = min(self._heap, key=lambda entry: (-entry[0], entry[1]))[2]
        return job.id, job.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Remove and run ``job_id``'s data through ``processor`` using the RetryPolicy."""
        job = self._ids.pop(job_id, None)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries += attempts - 1
        return success

    def remove_job(self, job_id: str) -> bool:
        """Drop a queued job without processing it."""
        job = self._ids.pop(job_id, None)
        if job is None:
            return False
        self._heap = [e for e in self._heap if e[2].id != job_id]
        heapq.heapify(self._heap)
        return True

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)