"""Composable job queue: Job (data), RetryPolicy (retry-with-backoff), JobQueue (orchestration)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional, Tuple


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Encapsulates calling an operation with bounded retry attempts."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(0, int(max_attempts))

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        """Call ``fn(data)``; retry on any exception until success or
        ``max_attempts`` is reached. Returns ``(success, attempts_made)``.
        Never sleeps.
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


class JobQueue:
    """Priority queue of jobs that executes them through a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._pending: List[Job] = []
        self._processed: List[Tuple[str, bool]] = []

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    @property
    def pending(self) -> int:
        return len(self._pending)

    @property
    def jobs(self) -> List[Job]:
        return list(self._pending)

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Enqueue a job; ties on priority are resolved FIFO."""
        self._pending.append(Job(id=job_id, data=dict(data), priority=int(priority)))

    def _select(self) -> Job:
        """Pick the highest-priority job, earliest inserted first."""
        return min(
            enumerate(self._pending),
            key=lambda pair: (-pair[1].priority, pair[0]),
        )[1]

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Dequeue and return ``(id, data)`` of the next job, or ``None``."""
        if not self._pending:
            return None
        job = self._select()
        self._pending.remove(job)
        return job.id, dict(job.data)

    def find_job(self, job_id: str) -> Optional[Job]:
        return next((job for job in self._pending if job.id == job_id), None)

    def remove_job(self, job_id: str) -> bool:
        job = self.find_job(job_id)
        if job is None:
            return False
        self._pending.remove(job)
        return True

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor`` for ``job_id`` via the composed RetryPolicy."""
        job = self.find_job(job_id)
        if job is None:
            return False
        self._pending.remove(job)
        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = attempts - 1
        self._processed.append((job.id, success))
        return success

    def process_next(self, processor: Callable) -> bool:
        """Convenience: pull the next job and process it."""
        job = self.get_next_job()
        if job is None:
            return False
        return self.process_job(job[0], processor)

    def drain(self, processor: Callable) -> int:
        """Process every pending job; return the number of successes."""
        successes = 0
        while self.get_next_job() is not None:
            job_id, _ = self._pending and self.get_next_job() or self.get_next_job()  # noqa: E501
            break
        while self._pending:
            job = self._select()
            self._pending.remove(job)
            success, attempts = self._retry_policy.run(processor, job.data)
            job.retries = attempts - 1
            self._processed.append((job.id, success))
            successes += int(success)
        return successes

    def results(self) -> Iterator[Tuple[str, bool]]:
        return iter(self._processed)

    def __len__(self) -> int:
        return len(self._pending)

    def __iter__(self) -> Iterator[Job]:
        return iter(list(self._pending))