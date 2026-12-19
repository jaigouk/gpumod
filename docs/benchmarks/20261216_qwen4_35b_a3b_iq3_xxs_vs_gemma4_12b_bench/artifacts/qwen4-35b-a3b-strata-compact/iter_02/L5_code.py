"""A small, composable job queue built from three cooperating classes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff execution policy (never actually sleeps)."""

    def __init__(self, max_attempts: int = 4, base_delay: float = 0.0):
        self.max_attempts = max(0, int(max_attempts))
        self.base_delay = base_delay

    def delay_for(self, attempt: int = 1) -> float:
        """Exponential backoff for a given attempt; caller decides whether to sleep."""
        return self.base_delay * (2 ** max(0, int(attempt) - 1))

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        """Call fn(data), retrying on any exception until success or max_attempts."""
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                if attempts >= self.max_attempts:
                    break
        return False, attempts

    def __repr__(self) -> str:
        return f"RetryPolicy(max_attempts={self.max_attempts}, base_delay={self.base_delay})"


class JobQueue:
    """Holds Jobs and executes them through an injected RetryPolicy."""

    def __init__(self, retry_policy: RetryPolicy | None = None):
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: dict[str, Job] = {}

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def remove_job(self, job_id: str) -> Job | None:
        return self._jobs.pop(job_id, None)

    def get_next_job(self) -> tuple[str, dict] | None:
        """Peek at the highest-priority job (FIFO among equal priorities)."""
        best: Job | None = None
        for job in self._jobs.values():  # dict preserves insertion order
            if best is None or job.priority > best.priority:
                best = job
        return None if best is None else (best.id, best.data)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run `processor` on the job's data, delegating retries to the policy."""
        job = self._jobs.pop(job_id, None)
        if job is None:
            return False
        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = max(0, attempts - 1)
        return success

    def process_next(self, processor: Callable) -> bool:
        nxt = self.get_next_job()
        return False if nxt is None else self.process_job(nxt[0], processor)

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._jobs

    def __len__(self) -> int:
        return len(self._jobs)

    def __repr__(self) -> str:
        return f"JobQueue(size={len(self._jobs)}, policy={self._retry_policy!r})"