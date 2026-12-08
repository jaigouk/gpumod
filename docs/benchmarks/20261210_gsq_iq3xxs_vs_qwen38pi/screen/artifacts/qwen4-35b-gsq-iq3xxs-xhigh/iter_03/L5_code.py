"""A small, composable job queue: Job, RetryPolicy, JobQueue (stdlib only)."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class Job:
    """A single unit of queued work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retries a callable until it succeeds or max_attempts is reached.

    Backoff is modelled, but never actually slept.
    """

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(1, int(max_attempts))

    @staticmethod
    def backoff_seconds(attempt: int, base: float = 0.0) -> float:
        """Exponential backoff delay for a given attempt (never slept)."""
        return base * (2 ** max(0, attempt - 1))

    def run(self, fn: Callable, data: Any) -> tuple[bool, int]:
        """Call fn(data), retrying on any exception.

        Returns (success, attempts_made).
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
        return f"RetryPolicy(max_attempts={self.max_attempts})"


class JobQueue:
    """Priority queue of Jobs, processed through a RetryPolicy."""

    def __init__(self, retry_policy: RetryPolicy | None = None) -> None:
        self.retry_policy: RetryPolicy = retry_policy or RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._heap: list[tuple[int, int, str]] = []
        self._queued_seq: dict[str, int] = {}
        self._counter = itertools.count()

    # -- producer side ---------------------------------------------------
    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Queue a job; re-adding an id refreshes it and re-schedules it."""
        job = self._jobs.get(job_id)
        if job is None:
            job = Job(id=job_id, data=data, priority=priority)
            self._jobs[job_id] = job
        else:
            job.data = data
            job.priority = priority
            job.retries = 0
        seq = next(self._counter)
        self._queued_seq[job_id] = seq
        heapq.heappush(self._heap, (-priority, seq, job_id))

    # -- scheduling side -------------------------------------------------
    def _pending_entries(self):
        for neg_priority, seq, job_id in self._heap:
            if job_id not in self._jobs or self._queued_seq.get(job_id) != seq:
                continue
            yield (neg_priority, seq), job_id

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Highest priority job (FIFO within a priority) without consuming it."""
        best_key = None
        best_id = None
        for key, job_id in self._pending_entries():
            if best_key is None or key < best_key:
                best_key, best_id = key, job_id
        if best_id is None:
            return None
        job = self._jobs[best_id]
        return job.id, job.data

    def get_next_job(self) -> tuple[str, dict] | None:
        """Consume and return the highest priority job's (id, data)."""
        while self._heap:
            _neg_priority, seq, job_id = heapq.heappop(self._heap)
            if job_id not in self._jobs or self._queued_seq.get(job_id) != seq:
                continue
            self._queued_seq.pop(job_id, None)
            job = self._jobs[job_id]
            return job.id, job.data
        return None

    @property
    def pending_count(self) -> int:
        return sum(1 for _ in self._pending_entries())

    def get_job(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    # -- consumer side ---------------------------------------------------
    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run `processor` on the job's data via the composed RetryPolicy."""
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = max(0, attempts - 1)
        self._queued_seq.pop(job_id, None)
        return success

    def process_next(self, processor: Callable) -> bool:
        """Consume the next job and process it; False if the queue is empty."""
        item = self.get_next_job()
        if item is None:
            return False
        return self.process_job(item[0], processor)

    def __len__(self) -> int:
        return self.pending_count