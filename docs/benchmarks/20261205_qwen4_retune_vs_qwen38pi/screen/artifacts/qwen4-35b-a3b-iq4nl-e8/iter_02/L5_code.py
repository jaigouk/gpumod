"""Composable job queue built from three small, standard-library-only classes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A single unit of work.

    Attributes:
        id: Unique identifier for the job.
        data: Payload handed to the processor.
        priority: Higher values are processed first.
        retries: Number of retry attempts already made for this job.
    """

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy.

    Runs a callable, retrying on any exception until it succeeds or the
    attempt budget is exhausted. No sleeping is performed.
    """

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(1, int(max_attempts))

    def run(self, fn: Callable, data: Any) -> tuple[bool, int]:
        """Execute ``fn(data)``, retrying on failure.

        Returns:
            A ``(success, attempts_made)`` tuple.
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
    """Priority queue that orchestrates :class:`Job` instances.

    Retry behaviour is delegated to an injected :class:`RetryPolicy`
    rather than reimplemented here.
    """

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self._jobs: dict[str, Job] = {}
        self._order: dict[str, int] = {}
        self._counter = 0
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()

    # ------------------------------------------------------------------ add

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Enqueue a job. Re-adding an id resets its payload and retries."""
        job = Job(id=job_id, data=data, priority=priority, retries=0)
        self._jobs[job_id] = job
        self._order[job_id] = self._counter
        self._counter += 1

    # -------------------------------------------------------------- remove

    def _pop_next(self) -> Optional[Job]:
        if not self._jobs:
            return None
        job_id = min(
            self._jobs,
            key=lambda jid: (-self._jobs[jid].priority, self._order[jid]),
        )
        job = self._jobs.pop(job_id)
        del self._order[job_id]
        return job

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return ``(id, data)`` of the highest-priority job.

        FIFO order is preserved among jobs sharing a priority.
        Returns ``None`` when the queue is empty.
        """
        job = self._pop_next()
        if job is None:
            return None
        return job.id, job.data

    # ------------------------------------------------------------- process

    def get_job(self, job_id: str) -> Optional[Job]:
        """Return the stored job without removing it, or ``None``."""
        return self._jobs.get(job_id)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor`` for ``job_id`` through the retry policy."""
        job = self._jobs.get(job_id)
        if job is None:
            return False

        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries += max(0, attempts - 1)
        return success

    # --------------------------------------------------------------- misc

    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs

    def clear(self) -> None:
        self._jobs.clear()
        self._order.clear()
        self._counter = 0