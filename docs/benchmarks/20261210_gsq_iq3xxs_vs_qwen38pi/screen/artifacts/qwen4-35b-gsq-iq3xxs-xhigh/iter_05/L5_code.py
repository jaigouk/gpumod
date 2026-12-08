"""A small, composable job queue: Job + RetryPolicy + JobQueue (stdlib only)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A single unit of work sitting in the queue."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0

    def record_attempts(self, attempts: int = 1) -> int:
        self.retries += attempts
        return self.retries


class RetryPolicy:
    """Retry-with-backoff policy.

    Runs ``fn(data)``, retrying on any exception until it succeeds or
    ``max_attempts`` is exhausted. No real sleeping is performed.
    """

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(int(max_attempts), 0)

    def backoff(self, attempt: int) -> float:
        """Nominal backoff delay for an attempt (never actually slept)."""
        return float(2 ** max(attempt - 1, 0))

    def run(self, fn: Callable, data: Any) -> tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                continue
        return False, attempts


class JobQueue:
    """Priority queue of jobs that processes them through a RetryPolicy."""

    def __init__(self, retry_policy: RetryPolicy | None = None) -> None:
        self.retry_policy: RetryPolicy = (
            retry_policy if retry_policy is not None else RetryPolicy()
        )
        self._jobs: dict[str, Job] = {}
        self._pending: list[str] = []
        self.completed: list[str] = []
        self.failed: list[str] = []

    # ------------------------------------------------------------------ jobs

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = self._jobs.get(job_id)
        if job is None:
            self._jobs[job_id] = Job(id=job_id, data=dict(data), priority=priority)
            self._pending.append(job_id)
        else:
            job.data = dict(data)
            job.priority = priority
            if job_id not in self._pending:
                self._pending.append(job_id)

    def get_next_job(self) -> tuple[str, dict] | None:
        job = self._highest_priority()
        if job is None:
            return None
        self._pending.remove(job.id)
        return job.id, job.data

    def peek_next_job(self) -> tuple[str, dict] | None:
        job = self._highest_priority()
        return None if job is None else (job.id, job.data)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"unknown job id: {job_id!r}")
        if job_id in self._pending:
            self._pending.remove(job_id)

        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = attempts
        (self.completed if success else self.failed).append(job_id)
        return success

    def process_next(self, processor: Callable) -> tuple[str, bool] | None:
        job = self.peek_next_job()
        if job is None:
            return None
        return job[0], self.process_job(job[0], processor)

    # -------------------------------------------------------------- helpers

    def _highest_priority(self) -> Job | None:
        best: Job | None = None
        for job_id in self._pending:
            job = self._jobs[job_id]
            if best is None or job.priority > best.priority:
                best = job
        return best

    @property
    def pending_ids(self) -> list[str]:
        return list(self._pending)

    def pending_count(self) -> int:
        return len(self._pending)

    def __len__(self) -> int:
        return len(self._pending)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._pending