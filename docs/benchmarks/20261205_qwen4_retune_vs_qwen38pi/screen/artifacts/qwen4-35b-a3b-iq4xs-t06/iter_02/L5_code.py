"""A small, composable job queue with retry-with-backoff.

Three classes:
    * ``Job``         -- the unit of work (plain data).
    * ``RetryPolicy`` -- retry/backoff behaviour, isolated and reusable.
    * ``JobQueue``    -- priority orchestration, delegating retries to a policy.

Standard library only.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A single unit of queued work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0

    def as_tuple(self) -> Tuple[str, dict]:
        """Return the public ``(id, data)`` view of this job."""
        return self.id, self.data


class RetryPolicy:
    """Retry a callable with exponential backoff (without sleeping).

    The backoff schedule is computed and exposed so callers/tests can observe
    it, but no time is ever actually spent waiting.
    """

    def __init__(
        self,
        max_attempts: int = 4,
        backoff_base: float = 0.0,
        backoff_cap: float = 60.0,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts
        self.backoff_base = backoff_base
        self.backoff_cap = backoff_cap
        #: backoff delays produced by the most recent ``run`` call
        self.last_backoffs: List[float] = field(default_factory=list).value

    def backoff_delay(self, attempt: int) -> float:
        """Delay that *would* follow ``attempt`` (1-based); never slept on."""
        if attempt < 1:
            return 0.0
        delay = self.backoff_base * (2 ** (attempt - 1))
        return min(delay, self.backoff_cap)

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        """Call ``fn(data)``, retrying on any exception.

        Returns ``(success, attempts_made)``.  ``attempts_made`` is the number
        of invocations performed (0 if ``max_attempts`` were nonsensical, which
        the constructor prevents).
        """
        attempts = 0
        backoffs: List[float] = []
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
            except Exception:
                if attempts < self.max_attempts:
                    backoffs.append(self.backoff_delay(attempts))
                continue
            self.last_backoffs = backoffs
            return True, attempts
        self.last_backoffs = backoffs
        return False, attempts


class JobQueue:
    """Priority job queue that composes a :class:`RetryPolicy`."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._pending: List[Tuple[int, int, str]] = []
        self._pending_ids: set[str] = set()
        self._counter = itertools.count()
        self.completed: List[Job] = []

    # ------------------------------------------------------------------ access
    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    @retry_policy.setter
    def retry_policy(self, policy: RetryPolicy) -> None:
        self._retry_policy = policy

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def pending_count(self) -> int:
        return len(self._pending_ids)

    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs

    def __iter__(self) -> Iterator[Job]:
        return iter(self._jobs.values())

    # ------------------------------------------------------------------ mutators
    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Register ``job_id``; highest ``priority`` wins, FIFO within a level."""
        job = self._jobs.get(job_id)
        if job is None:
            job = Job(id=job_id, data=data, priority=priority)
            self._jobs[job_id] = job
        else:
            job.data = data
            job.priority = priority
        if job_id not in self._pending_ids:
            heapq.heappush(self._pending, (-priority, next(self._counter), job_id))
            self._pending_ids.add(job_id)

    def get_next_job(self) -> Tuple[str, dict] | None:
        """Dequeue and return the highest-priority job's ``(id, data)``."""
        while self._pending:
            neg_priority, _seq, job_id = heapq.heappop(self._pending)
            if job_id not in self._pending_ids:
                continue  # stale entry (cancelled or already processed)
            job = self._jobs.get(job_id)
            if job is None:
                continue
            self._pending_ids.discard(job_id)
            return job.as_tuple()
        return None

    def cancel_job(self, job_id: str) -> bool:
        """Drop a job from the pending set; returns True if it was pending."""
        if job_id in self._pending_ids:
            self._pending_ids.discard(job_id)
            return True
        return False

    # ------------------------------------------------------------------ running
    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor`` for ``job_id`` under the composed retry policy."""
        job = self._jobs.get(job_id)
        if job is None:
            return False
        self.cancel_job(job_id)
        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries += attempts
        if success:
            self.completed.append(job)
        return success

    def process_next(self, processor: Callable) -> Tuple[str, bool] | None:
        """Convenience: dequeue the next job and process it."""
        nxt = self.get_next_job()
        if nxt is None:
            return None
        job_id, _data = nxt
        return job_id, self.process_job(job_id, processor)

    def process_all(self, processor: Callable) -> Dict[str, bool]:
        """Drain the queue, returning ``{job_id: success}`` in processing order."""
        results: Dict[str, bool] = {}
        while True:
            nxt = self.get_next_job()
            if nxt is None:
                break
            job_id, _data = nxt
            results[job_id] = self.process_job(job_id, processor)
        return results

    def reset(self) -> None:
        """Forget every job and clear pending work."""
        self._jobs.clear()
        self._pending.clear()
        self._pending_ids.clear()
        self._counter = itertools.count()
        self.completed.clear()