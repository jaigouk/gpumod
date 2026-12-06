"""Composable job queue: Job, RetryPolicy, JobQueue.

Standard library only.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Any, Callable, Optional

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A single unit of work moving through the queue."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy (no real sleeping)."""

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts: int = max_attempts

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        """Call ``fn(data)``, retrying on any exception.

        Returns ``(success, attempts_made)``. Never sleeps.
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

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"RetryPolicy(max_attempts={self.max_attempts!r})"


class JobQueue:
    """Priority queue of :class:`Job` objects driven by a :class:`RetryPolicy`.

    Higher ``priority`` values are dispatched first; ties are resolved FIFO.
    """

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self._retry_policy: RetryPolicy = retry_policy or RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._heap: list[tuple[int, int, str]] = []
        self._seq: dict[str, int] = {}
        self._counter = itertools.count()

    # ------------------------------------------------------------------ state
    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    @property
    def jobs(self) -> dict[str, Job]:
        """All known jobs, keyed by id (including already-dequeued ones)."""
        return self._jobs

    def __len__(self) -> int:
        return len(self._heap)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs

    # ------------------------------------------------------------- interface
    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Add (or replace) a job. Re-adding keeps the fresh priority/order."""
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
        seq = next(self._counter)
        self._seq[job_id] = seq
        heapq.heappush(self._heap, (-priority, seq, job_id))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Dequeue ``job_id`` (if queued) and run ``processor`` with retries.

        Raises ``KeyError`` for an unknown job id. Returns True on success.
        """
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"unknown job id: {job_id!r}")

        self._dequeue(job_id)
        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = attempts
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        """Return ``(id, data)`` of the highest-priority queued job, or None.

        The job is consumed from the queue.
        """
        while self._heap:
            _neg_priority, seq, job_id = heapq.heappop(self._heap)
            if self._seq.get(job_id) != seq:
                continue  # stale entry superseded by a later add_job()
            job = self._jobs.get(job_id)
            if job is None:  # pragma: no cover - defensive
                continue
            self._seq.pop(job_id, None)
            return job.id, job.data
        return None

    # -------------------------------------------------------------- internals
    def _dequeue(self, job_id: str) -> None:
        """Mark a job as no longer pending, invalidating its heap entry."""
        self._seq.pop(job_id, None)


def _run_all(queue: "JobQueue", processor: Callable) -> bool:
    """Drain the queue, returning True only if every job succeeded."""
    ok = True
    while True:
        nxt = queue.get_next_job()
        if nxt is None:
            break
        ok = processor and queue.process_job(nxt[0], processor) and ok
    return ok