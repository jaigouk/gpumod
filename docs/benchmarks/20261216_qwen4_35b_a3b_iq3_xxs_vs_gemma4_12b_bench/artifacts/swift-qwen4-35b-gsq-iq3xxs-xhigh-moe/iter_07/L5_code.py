"""Composable job queue: Job, RetryPolicy, JobQueue."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Tuple


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy (no actual sleeping)."""

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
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
    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._heap: list[tuple[int, int, str]] = []
        self._counter = itertools.count()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = self._jobs.get(job_id)
        if job is None:
            job = Job(id=job_id, data=dict(data), priority=priority)
            self._jobs[job_id] = job
        else:
            job.data = dict(data)
            job.priority = priority
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.policy.run(processor, job.data)
        job.retries += max(attempts - 1, 0)
        return success

    def get_next_job(self) -> Tuple[str, dict] | None:
        while self._heap:
            _neg_priority, _seq, job_id = heapq.heappop(self._heap)
            job = self._jobs.get(job_id)
            if job is None:
                continue
            del self._jobs[job_id]
            return job.id, dict(job.data)
        return None

    def __len__(self) -> int:
        return len(self._jobs)