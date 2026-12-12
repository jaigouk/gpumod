"""Composable job queue: Job (data), RetryPolicy (retries), JobQueue (orchestration)."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


@dataclass
class RetryPolicy:
    """Retry-with-backoff policy (does not actually sleep)."""

    max_attempts: int = 4

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            self.max_attempts = 1

    def run(self, fn: Callable[[Any], Any], data: Any) -> Tuple[bool, int]:
        """Call ``fn(data)`, retrying on any exception up to ``max_attempts`` times.

        Returns ``(success, attempts_made)``.
        """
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
    """Priority queue of Jobs, processed through an injected RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self._retry_policy: RetryPolicy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._order: Dict[str, int] = {}
        self._heap: List[Tuple[int, int, str]] = []
        self._counter = itertools.count()

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    def __len__(self) -> int:
        return len(self._jobs)

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Add (or replace) a job; re-added jobs keep FIFO position of the update."""
        job = self._jobs.get(job_id)
        if job is None:
            job = Job(id=job_id, data=data, priority=priority)
            self._jobs[job_id] = job
        else:
            job.data = data
            job.priority = priority
        seq = next(self._counter)
        self._order[job_id] = seq
        heapq.heappush(self._heap, (-priority, seq, job_id))

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Pop the highest-priority job (FIFO within a priority), or None if empty."""
        while self._heap:
            neg_priority, seq, job_id = heapq.heappop(self._heap)
            job = self._jobs.get(job_id)
            if job is None or self._order.get(job_id) != seq:
                continue  # stale entry from a re-added job
            del self._jobs[job_id]
            del self._order[job_id]
            return job.id, job.data
        return None

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        """Run ``processor`` on a queued job's data via RetryPolicy.

        Returns True if the job eventually succeeded.
        """
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = max(0, attempts - 1)
        return success