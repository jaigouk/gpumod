"""A small, composable priority job queue with retry support.

Standard library only.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

Processor = Callable[[dict], object]


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Encapsulates retry-with-backoff semantics (without sleeping)."""

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts

    def run(self, fn: Processor, data) -> Tuple[bool, int]:
        """Call ``fn(data)`, retrying on any exception.

        Returns ``(success, attempts_made)`` where ``attempts_made`` is
        the number of invocations performed (0 only if max_attempts < 1).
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

    def __repr__(self) -> str:
        return f"RetryPolicy(max_attempts={self.max_attempts!r})"


class JobQueue:
    """Priority queue of Jobs, processed through a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy: RetryPolicy = retry_policy or RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._heap: List[Tuple[int, int, str]] = []
        self._counter = itertools.count()

    # -- construction ---------------------------------------------------

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Enqueue a job; FIFO within the same priority level."""
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id))

    # -- inspection -----------------------------------------------------

    @property
    def jobs(self) -> Dict[str, Job]:
        """Read-only view of tracked jobs (pending + not yet processed)."""
        return dict(self._jobs)

    def pending(self) -> List[Job]:
        """Jobs still waiting, in the order they would be dequeued."""
        return [self._jobs[job_id] for _, _, job_id in sorted(self._heap)
                if job_id in self._jobs]

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Pop and return ``(id, data)`` of the highest-priority job."""
        while self._heap:
            _, _, job_id = heapq.heappop(self._heap)
            job = self._jobs.get(job_id)
            if job is None:  # stale entry for an already-processed job
                continue
            return job.id, job.data
        return None

    # -- processing -----------------------------------------------------

    def process_job(self, job_id: str, processor: Processor) -> bool:
        """Run ``job_id`` through the composed RetryPolicy."""
        job = self._jobs.pop(job_id, None)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = max(attempts - 1, 0)
        return success

    def process_all(self, processor: Processor) -> Dict[str, bool]:
        """Process every queued job in priority order."""
        results: Dict[str, bool] = {}
        while self._heap:
            _, _, job_id = heapq.heappop(self._heap)
            if job_id in self._jobs:
                results[job_id] = self.process_job(job_id, processor)
        return results

    def __len__(self) -> int:
        return len({job_id for _, _, job_id in self._heap if job_id in self._jobs})

    def __repr__(self) -> str:
        return f"JobQueue(pending={len(self)}, retry_policy={self.retry_policy!r})"