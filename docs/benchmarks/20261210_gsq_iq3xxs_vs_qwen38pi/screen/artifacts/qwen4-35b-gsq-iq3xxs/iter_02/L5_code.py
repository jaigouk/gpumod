"""A composable job queue built from three small classes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0

    def as_tuple(self) -> tuple[str, dict]:
        return (self.id, self.data)


class RetryPolicy:
    """Retry-with-backoff policy. Computes backoff delays but never sleeps."""

    def __init__(self, max_attempts: int = 4, base_delay: float = 0.0) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.max_attempts = max_attempts
        self.base_delay = base_delay

    def backoff_delay(self, attempt: int) -> float:
        """Exponential backoff for the given (1-based) attempt number."""
        return self.base_delay * (2 ** (attempt - 1))

    def run(self, fn: Callable, data: Any) -> tuple[bool, int]:
        """Call `fn(data)`, retrying on any exception until success or exhaustion.

        Returns (success, attempts_made). No sleeping is performed.
        """
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
            except Exception:
                if attempts >= self.max_attempts:
                    break
                self.backoff_delay(attempts)  # computed, not slept
            else:
                return True, attempts
        return False, attempts

    def __repr__(self) -> str:
        return f"RetryPolicy(max_attempts={self.max_attempts!r})"


class JobQueue:
    """Priority queue of jobs, delegating all retry logic to a RetryPolicy."""

    def __init__(self, retry_policy: RetryPolicy | None = None) -> None:
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._pending: list[Job] = []
        self._index: dict[str, Job] = {}

    # --- production ---------------------------------------------------

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._index[job_id] = job
        self._pending.append(job)

    # --- consumption --------------------------------------------------

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest-priority pending job (FIFO within a priority)."""
        if not self._pending:
            return None
        best_index = 0
        for i in range(1, len(self._pending)):
            if self._pending[i].priority > self._pending[best_index].priority:
                best_index = i
        job = self._pending.pop(best_index)
        return job.as_tuple()

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run `processor` for the job with `job_id`, using the composed RetryPolicy."""
        job = self._index.get(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = attempts
        if job in self._pending:
            self._pending.remove(job)
        return success

    # --- inspection ---------------------------------------------------

    def has_job(self, job_id: str) -> bool:
        return job_id in self._index

    def peek(self) -> Job | None:
        """Highest-priority pending job without removing it (FIFO tie-break)."""
        if not self._pending:
            return None
        best = self._pending[0]
        for job in self._pending[1:]:
            if job.priority > best.priority:
                best = job
        return best

    def pending_count(self) -> int:
        return len(self._pending)

    def __len__(self) -> int:
        return self.pending_count()

    def __repr__(self) -> str:
        return f"JobQueue(pending={self.pending_count()!r}, policy={self.retry_policy!r})"