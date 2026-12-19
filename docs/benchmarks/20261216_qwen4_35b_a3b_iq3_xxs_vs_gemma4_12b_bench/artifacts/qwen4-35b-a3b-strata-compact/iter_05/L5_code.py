"""A small, composable job queue built from three pieces: Job, RetryPolicy, JobQueue."""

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


class RetryPolicy:
    """Runs a callable, retrying on failure up to `max_attempts` times.

    Backoff accounting is performed without actually sleeping.
    """

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
        """Call `fn(data)`, retrying until success or attempts are exhausted.

        Returns (success, attempts_made).
        """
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
    """Priority job queue that delegates all retrying to a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._pending: List[Tuple[int, int, str]] = []  # (-priority, seq, id)
        self._seq = itertools.count()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Enqueue a job; ties on priority are resolved FIFO."""
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        heapq.heappush(self._pending, (-priority, next(self._seq), job_id))

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Pop the highest-priority pending job and return its (id, data)."""
        if not self._pending:
            return None
        _, _, job_id = heapq.heappop(self._pending)
        job = self._jobs.get(job_id)
        if job is None:
            return None
        return job.id, job.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run `processor(job.data)` under the retry policy; True on success."""
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"unknown job id: {job_id!r}")
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = max(attempts - 1, 0)
        return success