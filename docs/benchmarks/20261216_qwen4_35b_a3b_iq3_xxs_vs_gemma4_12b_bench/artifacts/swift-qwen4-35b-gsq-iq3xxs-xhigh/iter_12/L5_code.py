"""Composable job queue: Job (data), RetryPolicy (backoff-free retry), JobQueue (orchestration)."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Runs a callable, retrying on any exception until success or max_attempts."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(1, max_attempts)

    def run(self, fn: Callable, data: Any) -> tuple[bool, int]:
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
    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self._retry_policy = retry_policy or RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._heap: list[tuple[int, int, str]] = []
        self._counter = itertools.count()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id))

    def get_next_job(self) -> tuple[str, dict] | None:
        while self._heap:
            _neg_priority, _seq, job_id = self._heap[0]
            job = self._jobs.get(job_id)
            if job is None:
                heapq.heappop(self._heap)
                continue
            return job.id, job.data
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.pop(job_id, None)
        if job is None:
            return False
        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = attempts
        return success