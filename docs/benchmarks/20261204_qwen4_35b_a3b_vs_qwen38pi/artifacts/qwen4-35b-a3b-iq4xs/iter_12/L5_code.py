"""A small, composable job queue with pluggable retry-with-backoff policy.

Standard library only.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0

    def as_tuple(self) -> Tuple[str, dict]:
        return self.id, self.data


class RetryPolicy:
    """Encapsulates retrying a callable with exponential backoff.

    Backoff delays are computed (and therefore observable/testable) but never
    actually slept on.
    """

    def __init__(
        self,
        max_attempts: int = 4,
        base_delay: float = 0.0,
        factor: float = 2.0,
    ) -> None:
        self.max_attempts = max(0, int(max_attempts))
        self.base_delay = float(base_delay)
        self.factor = float(factor)

    def backoff_delay(self, attempt: int) -> float:
        """Delay that would be waited before retry ``attempt`` (1-based)."""
        attempt = max(1, int(attempt))
        return self.base_delay * (self.factor ** (attempt - 1))

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        """Call ``fn(data)``, retrying on any exception.

        Returns ``(success, attempts_made)``.
        """
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
            except Exception:
                if attempts >= self.max_attempts:
                    return False, attempts
                # The policy would sleep for self.backoff_delay(attempts) here.
                continue
            return True, attempts
        return False, attempts


class JobQueue:
    """Priority (max-first, FIFO within a priority) job queue.

    Composes a :class:`RetryPolicy` for execution; it never re-implements
    retry logic itself.
    """

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self._retry_policy: RetryPolicy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._heap: List[Tuple[int, int, str]] = []
        self._pending: Set[str] = set()
        self._counter = itertools.count()

    # -- introspection ---------------------------------------------------

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._pending

    def __len__(self) -> int:
        return len(self._pending)

    # -- queue operations ------------------------------------------------

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Register a job. Higher ``priority`` runs first; ties are FIFO."""
        job = Job(id=job_id, data=data, priority=int(priority))
        self._jobs[job_id] = job
        heapq.heappush(self._heap, (-job.priority, next(self._counter), job_id))
        self._pending.add(job_id)

    def peek_next_job(self) -> Optional[Tuple[str, dict]]:
        """Highest-priority pending job without removing it."""
        for _neg_priority, _seq, job_id in sorted(self._heap):
            job = self._jobs.get(job_id)
            if job is not None:
                return job.as_tuple()
        return None

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Remove and return the highest-priority job's ``(id, data)``."""
        while self._heap:
            _neg_priority, _seq, job_id = heapq.heappop(self._heap)
            job = self._jobs.get(job_id)
            if job is None or job_id not in self._pending:
                continue
            self._pending.discard(job_id)
            return job.as_tuple()
        return None

    # -- execution -------------------------------------------------------

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor`` for ``job_id`` through the composed retry policy."""
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"Unknown job id: {job_id!r}")

        self._pending.discard(job_id)
        job.retries = 0

        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = max(0, attempts - 1)
        return success

    def process_next(self, processor: Callable) -> Optional[bool]:
        """Dequeue the next job and process it; ``None`` when the queue is empty."""
        nxt = self.get_next_job()
        if nxt is None:
            return None
        return self.process_job(nxt[0], processor)