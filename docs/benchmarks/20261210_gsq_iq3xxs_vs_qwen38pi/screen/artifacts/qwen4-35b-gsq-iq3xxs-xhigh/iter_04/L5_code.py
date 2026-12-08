"""Composable job queue: Job, RetryPolicy, JobQueue.

Standard library only.
"""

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
    pending: bool = True


class RetryPolicy:
    """Retry-with-backoff policy.

    Retries ``fn`` on any exception until it succeeds or ``max_attempts`` is
    exhausted.  Backoff is computed but never actually slept on.
    """

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max_attempts

    def backoff(self, attempt: int) -> float:
        """Delay that *would* be used before retry ``attempt`` (never slept)."""
        return float(2 ** max(0, attempt - 1)) * 0.01

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
        """Call ``fn(data)``, retrying on exceptions.

        Returns ``(success, attempts_made)``.
        """
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                self.backoff(attempts)  # deliberately no time.sleep()
        return False, attempts

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"RetryPolicy(max_attempts={self.max_attempts!r})"


class JobQueue:
    """Priority (highest-first, FIFO within a priority) job queue."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy: RetryPolicy = retry_policy or RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._heap: List[Tuple[int, int, str]] = []
        self._counter = itertools.count()

    # ------------------------------------------------------------------
    # enqueue
    # ------------------------------------------------------------------
    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = self._jobs.get(job_id)
        if job is None:
            job = Job(id=job_id, data=data, priority=priority)
            self._jobs[job_id] = job
        else:
            job.data = data
            job.priority = priority
            job.retries = 0
            job.pending = True
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id))

    # ------------------------------------------------------------------
    # dequeue
    # ------------------------------------------------------------------
    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Pop the highest-priority pending job as ``(id, data)``.

        FIFO order within the same priority.  ``None`` when empty.
        """
        while self._heap:
            neg_priority, _seq, job_id = heapq.heappop(self._heap)
            job = self._jobs.get(job_id)
            if job is None or not job.pending:
                continue  # stale entry (superseded or already handled)
            job.pending = False
            return job.id, job.data
        return None

    # ------------------------------------------------------------------
    # processing (delegated to RetryPolicy)
    # ------------------------------------------------------------------
    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = max(0, attempts - 1)
        if success:
            job.pending = False
        return success

    # ------------------------------------------------------------------
    # introspection helpers
    # ------------------------------------------------------------------
    def peek(self) -> Optional[Job]:
        for neg_priority, _seq, job_id in sorted(self._heap):
            job = self._jobs.get(job_id)
            if job is not None and job.pending:
                return job
        return None

    def pending_ids(self) -> List[str]:
        jobs = [self._jobs[jid] for jid in self._jobs.values() if self._jobs[jid].pending]
        jobs.sort(key=lambda j: (-j.priority,))
        return [job.id for job in jobs]

    @property
    def jobs(self) -> Dict[str, Job]:
        return dict(self._jobs)

    def pending_count(self) -> int:
        return sum(1 for job in self._jobs.values() if job.pending)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs

    def __len__(self) -> int:
        return self.pending_count()

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"JobQueue(pending={self.pending_count()}, retries={self.retry_policy!r})"