"""Composable job queue: Job, RetryPolicy and JobQueue (standard library only)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple


@dataclass
class Job:
    """A single unit of work tracked by the queue."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Encapsulates retry-with-backoff; delays are computed, never slept."""

    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max(1, int(max_attempts))

    def backoff_delay(self, attempt: int, base: float = 0.0) -> float:
        """Exponential backoff for an attempt (run() never sleeps on it)."""
        return base * (2 ** max(0, attempt - 1))

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                self.backoff_delay(attempts)
        return False, attempts


class JobQueue:
    """Priority queue of Jobs, orchestrated through a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None):
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._pending: List[Job] = []
        self._known: Dict[str, Job] = {}
        self._finished: List[Job] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._pending = [job for job in self._pending if job.id != job_id]
        job = Job(id=job_id, data=data, priority=priority, retries=0)
        self._known[job_id] = job
        self._pending.append(job)

    def peek_next_job(self) -> Optional[Job]:
        """Highest-priority pending job, FIFO within the same priority."""
        if not self._pending:
            return None
        best = 0
        for index in range(1, len(self._pending)):
            if self._pending[index].priority > self._pending[best].priority:
                best = index
        return self._pending[best]

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Take the next job off the queue and return its (id, data)."""
        if not self._pending:
            return None
        best = 0
        for index in range(1, len(self._pending)):
            if self._pending[index].priority > self._pending[best].priority:
                best = index
        job = self._pending.pop(best)
        return job.id, job.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._known.get(job_id)
        if job is None:
            return False
        self._pending = [pending for pending in self._pending if pending.id != job_id]
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = max(0, attempts - 1)
        self._finished.append(job)
        return success

    def retry_policy_for(self) -> RetryPolicy:
        return self.retry_policy

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def __len__(self) -> int:
        return len(self._pending)

    def __iter__(self):
        return iter(self._pending)