"""Composable job queue: Job, RetryPolicy, JobQueue (standard library only)."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Job:
    id: str
    data: dict = field(default_factory=dict)
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy (no sleeping performed)."""

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        attempts = 0
        for attempt in range(1, self.max_attempts + 1):
            attempts = attempt
            try:
                fn(data)
            except Exception:
                continue
            return True, attempts
        return False, attempts


class JobQueue:
    """Priority queue (FIFO within equal priority) that executes via RetryPolicy."""

    def __init__(self, policy: RetryPolicy | None = None) -> None:
        self.policy = policy if policy is not None else RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._heap: list[tuple[int, int, str]] = []
        self._seq = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=dict(data), priority=priority)
        self._jobs[job_id] = job
        self._seq += 1
        heapq.heappush(self._heap, (-priority, self._seq, job_id))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"unknown job id: {job_id}")
        success, attempts = self.policy.run(processor, job.data)
        job.retries = attempts
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        while self._heap:
            _neg_priority, _seq, job_id = self._heap[0]
            job = self._jobs.get(job_id)
            if job is None:
                heapq.heappop(self._heap)
                continue
            return job.id, job.data
        return None

    def __len__(self) -> int:
        return len(self._jobs)