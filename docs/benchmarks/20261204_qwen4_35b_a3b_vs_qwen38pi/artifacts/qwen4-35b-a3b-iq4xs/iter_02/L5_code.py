"""Composable job queue: `Job`, `RetryPolicy`, `JobQueue`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict = field(default_factory=dict)
    priority: int = 0
    retries: int = 0

    def as_tuple(self) -> tuple[str, dict]:
        return self.id, self.data


class RetryPolicy:
    """Retry-with-backoff policy.

    Backoff delays are computed (see `backoff_for`) but never slept on.
    """

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(0, int(max_attempts))

    def attempts(self) -> int:
        return self.max_attempts

    def backoff_for(self, attempt: int) -> float:
        """Delay (seconds) that would precede `attempt`; never applied."""
        return float(2 ** max(0, attempt - 1))

    def run(self, fn: Callable, data: Any = None) -> tuple[bool, int]:
        """Call `fn(data)`, retrying on any exception.

        Returns `(success, attempts_made)`.
        """
        attempts = 0
        for attempt in range(1, self.max_attempts + 1):
            attempts = attempt
            try:
                fn(data)
            except Exception:
                continue
            return True, attempts
        return False, attempts


class JobQueue:
    """Priority queue (FIFO within equal priority) driven by a RetryPolicy."""

    def __init__(
        self,
        retry_policy: Optional[RetryPolicy] = None,
        max_attempts: int = 4,
    ) -> None:
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy(max_attempts)
        self._jobs: dict[str, Job] = {}

    # -- queue management -------------------------------------------------
    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority, retries=0)

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def peek_next_job(self) -> Optional[Job]:
        """Highest priority job without removing it; FIFO on ties."""
        best: Optional[Job] = None
        for job in self._jobs.values():  # insertion order == FIFO
            if best is None or job.priority > best.priority:
                best = job
        return best

    def get_next_job(self) -> tuple[str, dict] | None:
        """Dequeue and return `(id, data)` of the highest-priority job."""
        job = self.peek_next_job()
        if job is None:
            return None
        self._jobs.pop(job.id, None)
        return job.id, job.data

    def jobs(self) -> list[Job]:
        return list(self._jobs.values())

    def __len__(self) -> int:
        return len(self._jobs)

    # -- execution --------------------------------------------------------
    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run `processor(data)` under the composed retry policy."""
        job = self._jobs.get(job_id)
        if job is None:
            job = Job(id=job_id)
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = max(0, attempts - 1)
        return success

    def process_next(self, processor: Callable) -> bool:
        """Dequeue the next job and process it."""
        item = self.get_next_job()
        if item is None:
            return False
        return self.process_job(item[0], processor)

    def process_all(self, processor: Callable) -> dict[str, bool]:
        results: dict[str, bool] = {}
        while True:
            item = self.get_next_job()
            if item is None:
                break
            results[item[0]] = self.process_job(item[0], processor)
        return results

    def clear(self) -> None:
        self._jobs.clear()

    def __repr__(self) -> str:
        return f"JobQueue(pending={len(self._jobs)}, max_attempts={self.retry_policy.max_attempts})"