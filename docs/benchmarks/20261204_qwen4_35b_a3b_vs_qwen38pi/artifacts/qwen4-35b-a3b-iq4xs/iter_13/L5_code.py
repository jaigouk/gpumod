"""A small, composable job queue built only on the standard library."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Job:
    """A single unit of work handled by the queue."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retries a callable with exponential backoff bookkeeping (no sleeping)."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(1, int(max_attempts))

    def backoff_for(self, attempt: int) -> float:
        """Exponential delay that *would* be used before the next attempt."""
        return float(2 ** max(0, attempt - 1))

    def run(self, fn: Callable, data: Any) -> tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
            except Exception:
                continue
            return True, attempts
        return False, attempts


class JobQueue:
    """Priority-ordered job queue that delegates retries to a RetryPolicy."""

    def __init__(self, retry_policy: RetryPolicy | None = None) -> None:
        self._jobs: dict[str, Job] = {}
        self._order: dict[str, int] = {}
        self._counter = itertools.count()
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()

    # ------------------------------------------------------------------ add

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        if job_id in self._jobs:
            # Replace in place but keep the original insertion position.
            self._jobs[job_id] = job
            return
        self._jobs[job_id] = job
        self._order[job_id] = next(self._counter)

    # ----------------------------------------------------------------- read

    def get_next_job(self) -> tuple[str, dict] | None:
        """Peek at the highest-priority job (FIFO within equal priority)."""
        job = self._select()
        if job is None:
            return None
        return job.id, job.data

    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs

    # -------------------------------------------------------------- process

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"unknown job id: {job_id!r}")

        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries += attempts - 1
        return success

    def process_next(self, processor: Callable) -> bool:
        nxt = self.get_next_job()
        if nxt is None:
            return False
        return self.process_job(nxt[0], processor)

    # ------------------------------------------------------------- helpers

    def _select(self) -> Job | None:
        if not self._jobs:
            return None
        return max(
            self._jobs.values(),
            key=lambda job: (job.priority, -self._order[job.id]),
        )

    def pending(self) -> list[Job]:
        return sorted(
            self._jobs.values(),
            key=lambda job: (-job.priority, self._order[job.id]),
        )