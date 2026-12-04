"""A small, composable job queue built only on the standard library."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A single unit of work managed by :class:`JobQueue`."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy (backoff accounting only, no sleeping)."""

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts: int = max_attempts

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        """Call ``fn(data)`` up to ``max_attempts`` times.

        Returns ``(success, attempts_made)``.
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

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"RetryPolicy(max_attempts={self.max_attempts!r})"


class JobQueue:
    """Priority queue of :class:`Job` objects, processed via a :class:`RetryPolicy`."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy: RetryPolicy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._pending: List[Tuple[int, int, str]] = []  # (-priority, sequence, job_id)
        self._counter = itertools.count()
        self.results: Dict[str, bool] = {}

    # ------------------------------------------------------------------ adding

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Enqueue a job; re-adding an id replaces its previous pending entry."""
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
        heapq.heappush(self._pending, (-priority, next(self._counter), job_id))

    # --------------------------------------------------------------- retrieving

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Pop and return the ``(id, data)`` of the highest-priority job.

        Ties are broken FIFO by insertion order.  Returns ``None`` if empty.
        """
        while self._pending:
            _, _, job_id = heapq.heappop(self._pending)
            job = self._jobs.get(job_id)
            if job is None:
                continue
            return job.id, job.data
        return None

    def peek_next_job(self) -> Optional[Tuple[str, dict]]:
        """Return the next job without removing it."""
        if not self._pending:
            return None
        job = self._jobs.get(self._pending[0][2])
        if job is None:
            return None
        return job.id, job.data

    # --------------------------------------------------------------- processing

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor`` for ``job_id`` under the composed retry policy."""
        job = self._jobs.get(job_id)
        if job is None:
            return False

        self._drop_pending(job_id)

        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = max(attempts - 1, 0)
        self.results[job_id] = success
        return success

    def process_next(self, processor: Callable) -> Optional[bool]:
        """Convenience: process the next queued job, if any."""
        nxt = self.get_next_job()
        if nxt is None:
            return None
        return self.process_job(nxt[0], processor)

    # ----------------------------------------------------------------- internals

    def _drop_pending(self, job_id: str) -> None:
        self._pending = [entry for entry in self._pending if entry[2] != job_id]
        heapq.heapify(self._pending)

    # ------------------------------------------------------------------ helpers

    def __len__(self) -> int:
        return len(self._pending)

    @property
    def jobs(self) -> Dict[str, Job]:
        return dict(self._jobs)

    @property
    def is_empty(self) -> bool:
        return not self._pending

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"JobQueue(pending={len(self._pending)}, policy={self.retry_policy!r})"