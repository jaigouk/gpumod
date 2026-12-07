"""Composable job queue built from three small classes: Job, RetryPolicy, JobQueue."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retries a callable until it succeeds or max_attempts is exhausted.

    No sleeping is performed: retries are immediate.
    """

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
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

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"RetryPolicy(max_attempts={self.max_attempts!r})"


class JobQueue:
    """Priority queue of Jobs, executed through a composed RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: Dict[str, Job] = {}
        self._pending: List[Job] = []

    # -- queue management -------------------------------------------------

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        self._pending.append(job)

    def get_next_job(self) -> Tuple[str, dict] | None:
        """Pop the highest-priority job (FIFO within a priority level)."""
        if not self._pending:
            return None
        best_index = 0
        for index in range(1, len(self._pending)):
            if self._pending[index].priority > self._pending[best_index].priority:
                best_index = index
        job = self._pending.pop(best_index)
        return job.id, job.data

    def peek_next_job(self) -> Job | None:
        """Highest-priority pending job without removing it."""
        if not self._pending:
            return None
        best = self._pending[0]
        for job in self._pending[1:]:
            if job.priority > best.priority:
                best = job
        return best

    def get_job(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    # -- execution --------------------------------------------------------

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run a pending job's data through `processor` via the RetryPolicy."""
        job = self._jobs.get(job_id)
        if job is None:
            return False

        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries += attempts - 1

        if not success and job in self._pending:
            self._pending.remove(job)
        elif success and job in self._pending:
            self._pending.remove(job)

        return success

    def process_next(self, processor: Callable) -> Tuple[str, bool] | None:
        """Pop the next job and process it; returns (job_id, success)."""
        next_item = self.get_next_job()
        if next_item is None:
            return None
        job_id, _data = next_item
        return job_id, self.process_job(job_id, processor)

    def __len__(self) -> int:
        return len(self._pending)