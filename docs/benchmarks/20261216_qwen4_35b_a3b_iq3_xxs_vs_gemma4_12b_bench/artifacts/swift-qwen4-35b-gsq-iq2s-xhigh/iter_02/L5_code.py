"""Composable job queue built from three small classes.

Job        - immutable-ish record of work.
RetryPolicy- retry-with-backoff execution strategy (no real sleeping).
JobQueue   - priority/FIFO orchestration that composes a RetryPolicy.

Standard library only.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Executes a callable, retrying on exceptions up to ``max_attempts``."""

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
            except Exception:
                continue
            return True, attempts
        return False, attempts


class JobQueue:
    """Priority queue (highest priority first, FIFO within a priority)."""

    def __init__(self, policy: Optional[RetryPolicy] = None) -> None:
        self.policy = policy if policy is not None else RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._heap: list = []
        self._counter = itertools.count()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        heapq.heappush(self._heap, (-priority, next(self._counter), job))

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        while self._heap:
            neg_priority, _, job = heapq.heappop(self._heap)
            current = self._jobs.get(job.id)
            if current is None:
                continue
            # Skip stale entries (an add may have replaced an earlier job).
            if (-current.priority, job.data) != (-job.priority, job.data):
                continue
            self._jobs.pop(job.id, None)
            return job.id, job.data
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.policy.run(processor, job.data)
        job.retries += attempts
        return success

    def peek_next_job(self) -> Optional[Tuple[str, dict]]:
        """Highest-priority job without removing it."""
        if not self._heap:
            return None
        _, _, job = self._heap[0]
        return job.id, job.data

    def __len__(self) -> int:
        return len(self._jobs)