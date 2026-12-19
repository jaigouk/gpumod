"""A small priority job queue composed of Job, RetryPolicy, and JobQueue."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Any, Callable, Optional

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retries a callable until it succeeds or max_attempts is reached.

    Backoff delays are computed but never actually slept.
    """

    def __init__(self, max_attempts: int = 4, base_delay: float = 0.0) -> None:
        self.max_attempts = max(1, int(max_attempts))
        self.base_delay = float(base_delay)
        self.delays: list[float] = []

    def backoff(self, attempt: int) -> float:
        """Exponential backoff for the given (1-based) attempt number."""
        return self.base_delay * (2 ** (attempt - 1))

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
            except Exception:
                if attempts < self.max_attempts:
                    self.delays.append(self.backoff(attempts))
                continue
            return True, attempts
        return False, attempts


class JobQueue:
    """Priority queue of Jobs, processed through a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._current: dict[str, tuple[int, int]] = {}
        self._heap: list[tuple[int, int, str]] = []
        self._seq = itertools.count()

    def __len__(self) -> int:
        return len(self._jobs)

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
        seq = next(self._seq)
        self._current[job_id] = (priority, seq)
        heapq.heappush(self._heap, (-priority, seq, job_id))

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = attempts
        return success

    def process_next(self, processor: Callable) -> Optional[bool]:
        next_job = self.get_next_job()
        if next_job is None:
            return None
        job_id, data = next_job
        return self.process_job(job_id, processor)

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        while self._heap:
            neg_priority, seq, job_id = heapq.heappop(self._heap)
            current = self._current.get(job_id)
            if current is None or current != (-neg_priority, seq):
                continue  # stale entry (job replaced or removed)
            job = self._jobs.pop(job_id)
            self._current.pop(job_id, None)
            return job.id, job.data
        return None

    def pending_ids(self) -> list[str]:
        return [entry[2] for entry in sorted(self._heap)]