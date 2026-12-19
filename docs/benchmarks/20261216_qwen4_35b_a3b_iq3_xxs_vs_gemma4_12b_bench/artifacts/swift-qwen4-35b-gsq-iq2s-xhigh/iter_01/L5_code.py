"""Composable job queue: Job, RetryPolicy, JobQueue."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from itertools import count
from typing import Any, Callable, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy. Never sleeps; backoff is computed, not slept."""

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts

    def backoff(self, attempt: int) -> float:
        """Exponential backoff in seconds (computed only, never slept)."""
        return 2.0 ** max(0, attempt - 1)

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                if attempts >= self.max_attempts:
                    return False, attempts
        return False, attempts


class JobQueue:
    """Priority queue of Jobs, executed through a RetryPolicy."""

    def __init__(self, policy: Optional[RetryPolicy] = None) -> None:
        self.policy = policy or RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._heap: list[tuple[int, int, str]] = []
        self._seq = count()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        heapq.heappush(self._heap, (-priority, next(self._seq), job_id))

    def peek(self) -> Optional[Job]:
        while self._heap:
            _, _, job_id = self._heap[0]
            job = self._jobs.get(job_id)
            if job is None:
                heapq.heappop(self._heap)
                continue
            return job
        return None

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        job = self.peek()
        if job is None:
            return None
        return job.id, job.data

    def complete_job(self, job_id: str) -> Optional[Job]:
        job = self._jobs.pop(job_id, None)
        return job

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"unknown job id: {job_id!r}")
        success, attempts = self.policy.run(processor, job.data)
        job.retries = attempts
        if success:
            self._jobs.pop(job_id, None)
            while self._heap and self._heap[0][2] not in self._jobs:
                heapq.heappop(self._heap)
        return success

    def __len__(self) -> int:
        return len(self._jobs)