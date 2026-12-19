"""Composable job queue: Job (data), RetryPolicy (retries), JobQueue (orchestration)."""

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Tuple


@dataclass
class Job:
    """A unit of work with a payload and a priority."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy; pure composition, no sleeping."""

    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max(1, max_attempts)

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
        """Call fn(data), retrying on any exception until success or attempts run out."""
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
    """Priority queue (FIFO within a priority) driven by a RetryPolicy."""

    def __init__(self, policy: Optional[RetryPolicy] = None):
        self.policy = policy if policy is not None else RetryPolicy()
        self.jobs: dict[str, Job] = {}
        self._heap: list[Tuple[int, int, str]] = []
        self._counter = itertools.count()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = self.jobs.get(job_id)
        if job is None:
            job = Job(id=job_id, data=dict(data), priority=priority)
            self.jobs[job_id] = job
            heapq.heappush(self._heap, (-job.priority, next(self._counter), job_id))
        else:
            job.data = dict(data)
            job.priority = priority
            heapq.heappush(self._heap, (-job.priority, next(self._counter), job_id))

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Pop and return the highest-priority job's (id, data); None if empty."""
        while self._heap:
            _, _, job_id = heapq.heappop(self._heap)
            job = self.jobs.get(job_id)
            if job is None:
                continue
            del self.jobs[job_id]
            return job.id, job.data
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run job_id through the composed RetryPolicy; record retries."""
        job = self.jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.policy.run(processor, job.data)
        job.retries = max(job.retries, attempts - 1)
        return success