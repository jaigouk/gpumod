"""Composable job queue: Job (data), RetryPolicy (retry-with-backoff), JobQueue (orchestration)."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from itertools import count
from typing import Callable, Optional


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Encapsulates retry logic with a bounded number of attempts (no sleeping)."""

    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max(1, int(max_attempts))

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        """Call fn(data), retrying on any exception until success or max_attempts."""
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
    """Orchestrates Jobs, delegating all retry behavior to a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None):
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._pending: set[str] = set()
        self._heap: list[tuple[int, int, str]] = []
        self._counter = count()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
        self._pending.add(job_id)
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id))

    def _prune(self) -> None:
        while self._heap:
            job_id = self._heap[0][2]
            if job_id not in self._pending or job_id not in self._jobs:
                heapq.heappop(self._heap)
            else:
                break

    def get_next_job(self) -> tuple[str, dict] | None:
        """Highest priority first; FIFO among equal priorities. Non-destructive."""
        self._prune()
        if not self._heap:
            return None
        job = self._jobs[self._heap[0][2]]
        return job.id, job.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries += attempts - 1
        if success:
            self._pending.discard(job_id)
            self._prune()
        return success

    def __len__(self) -> int:
        self._prune()
        return len(self._pending)