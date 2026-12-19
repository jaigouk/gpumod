"""Composable job queue built from Job, RetryPolicy, and JobQueue."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple


@dataclass
class Job:
    """A single unit of work in the queue."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0

    def __lt__(self, other: "Job") -> bool:
        """Order by descending priority, then by insertion order (FIFO)."""
        if not isinstance(other, Job):
            return NotImplemented
        return (self.priority, -self.seq) > (other.priority, -other.seq)

    seq: int = field(default=0, compare=False, repr=False)


class RetryPolicy:
    """Retry-with-backoff policy (no real sleeping)."""

    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max(0, int(max_attempts))

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        """Call fn(data), retrying on exception up to max_attempts.

        Returns (success, attempts_made). Does not sleep between attempts.
        """
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                pass
        return False, attempts


class JobQueue:
    """Orchestrates Jobs using a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None):
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._heap: list[Tuple[int, int, Job]] = []
        self._counter = 0
        self._jobs: dict[str, Job] = {}

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Enqueue a job; replaces any existing job with the same id."""
        self._counter += 1
        job = Job(id=job_id, data=data, priority=priority, seq=self._counter)
        self._jobs.pop(job_id, None)
        self._jobs[job_id] = job
        heapq.heappush(self._heap, (-priority, self._counter, job))

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Pop and return the highest-priority job as (id, data)."""
        while self._heap:
            _, _, job = heapq.heappop(self._heap)
            if self._jobs.get(job.id) is job:
                del self._jobs[job.id]
                return job.id, job.data
        return None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run the job identified by job_id through the retry policy."""
        job = self._jobs.get(job_id)
        if job is None:
            return False

        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries += max(0, attempts - 1)
        if success:
            del self._jobs[job_id]
            self._heap = [
                item for item in self._heap if item[2].id != job_id
            ]
            heapq.heapify(self._heap)
        return success