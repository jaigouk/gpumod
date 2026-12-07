"""A small, composable job queue with a retry-with-backoff policy.

Standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional


@dataclass
class Job:
    """A single unit of work queued for processing."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Encapsulates retry-with-backoff.

    Calls ``fn(data)`` and retries on any exception until it succeeds or
    ``max_attempts`` is reached. No sleeping is performed: backoff is
    simulated by the (overridable) ``on_retry`` hook.
    """

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 0:
            raise ValueError("max_attempts must be non-negative")
        self.max_attempts = max_attempts

    def backoff(self, attempt: int) -> float:
        """Simulated backoff for ``attempt`` (1-based). Never slept."""
        return float(2 ** (attempt - 1))

    def on_retry(self, attempt: int, error: BaseException) -> None:
        """Hook invoked before a retry; deliberately does not sleep."""

    def run(self, fn: Callable, data: Any = None) -> tuple[bool, int]:
        """Run ``fn(data)`` with retries.

        Returns ``(success, attempts_made)`` where ``attempts_made`` is the
        number of times ``fn`` was actually called.
        """
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception as exc:
                if attempts >= self.max_attempts:
                    break
                self.on_retry(attempts, exc)
        return False, attempts


class JobQueue:
    """Orchestrates :class:`Job` instances using a composed :class:`RetryPolicy`."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._seq: dict[str, int] = {}
        self._counter = 0

    @property
    def policy(self) -> RetryPolicy:
        return self.retry_policy

    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs

    def __iter__(self) -> Iterator[Job]:
        return iter(self.pending())

    def pending(self) -> list[Job]:
        """Jobs in scheduling order: highest priority first, FIFO within a priority."""
        return sorted(
            self._jobs.values(),
            key=lambda job: (-job.priority, self._seq[job.id]),
        )

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Enqueue a job (re-adding an existing id replaces its payload)."""
        if job_id in self._jobs:
            self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
        else:
            self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
            self._counter += 1
            self._seq[job_id] = self._counter

    def remove_job(self, job_id: str) -> Optional[Job]:
        self._seq.pop(job_id, None)
        return self._jobs.pop(job_id, None)

    def get_next_job(self) -> tuple[str, dict] | None:
        """Highest-priority job as ``(id, data)``, or ``None`` when empty."""
        if not self._jobs:
            return None
        job = self.pending()[0]
        return job.id, job.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor(job.data)`` under the composed retry policy."""
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries += max(attempts - 1, 0)
        return success

    def process_next(self, processor: Callable) -> tuple[str, bool] | None:
        """Pop the next job and process it; returns ``(id, success)`` or ``None``."""
        nxt = self.get_next_job()
        if nxt is None:
            return None
        job_id, _data = nxt
        return job_id, self.process_job(job_id, processor)

    def process_all(self, processor: Callable) -> dict[str, bool]:
        """Process every queued job in scheduling order."""
        return {job.id: self.process_job(job.id, processor) for job in self.pending()}