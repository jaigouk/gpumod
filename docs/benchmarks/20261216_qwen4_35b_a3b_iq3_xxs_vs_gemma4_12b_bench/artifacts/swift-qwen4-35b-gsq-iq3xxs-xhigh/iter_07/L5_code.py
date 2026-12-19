"""Composable job queue: Job, RetryPolicy, JobQueue."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Encapsulates retry-with-backoff (no sleeping performed)."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(0, max_attempts)

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        """Call fn(data), retrying on any exception up to max_attempts times."""
        attempts = 0
        for attempts in range(1, self.max_attempts + 1):
            try:
                fn(data)
                return True, attempts
            except Exception:
                continue
        return False, attempts


class JobQueue:
    """Priority queue (FIFO within equal priority) of Jobs."""

    def __init__(self, policy: Optional[RetryPolicy] = None) -> None:
        self._jobs: dict[str, Job] = {}
        self._heap: list[Tuple[int, int, str]] = []  # (-priority, seq, job_id)
        self._seq = 0
        self._policy = policy if policy is not None else RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
        heapq.heappush(self._heap, (-priority, self._seq, job_id))
        self._seq += 1

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Highest-priority job's (id, data); FIFO among equal priorities."""
        while self._heap:
            _, _, job_id = self._heap[0]
            if job_id in self._jobs:
                job = self._jobs[job_id]
                return job.id, job.data
            heapq.heappop(self._heap)
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self._policy.run(processor, job.data)
        job.retries = max(0, attempts - 1)
        return success