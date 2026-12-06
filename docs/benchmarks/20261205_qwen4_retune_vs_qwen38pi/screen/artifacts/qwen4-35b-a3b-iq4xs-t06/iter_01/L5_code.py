"""Composable job queue built from three small pieces: Job, RetryPolicy, JobQueue."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.data, dict):
            raise TypeError("Job.data must be a dict")

    @property
    def attempts(self) -> int:
        """Total attempts implied by the retry counter (first try + retries)."""
        return self.retries + 1


class RetryPolicy:
    """Retry-with-backoff policy. Retries are counted, never slept on."""

    def __init__(self, max_attempts: int = 4) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts: int = int(max_attempts)

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        """Call ``fn(data)`` up to ``max_attempts`` times.

        Returns ``(success, attempts_made)``. No sleeping is performed.
        """
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
            except Exception:
                if attempts >= self.max_attempts:
                    return False, attempts
                continue
            return True, attempts
        return False, attempts

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"RetryPolicy(max_attempts={self.max_attempts})"


class JobQueue:
    """Priority queue of :class:`Job` objects, processed via a :class:`RetryPolicy`."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None) -> None:
        self._jobs: Dict[str, Job] = {}
        self._order: List[str] = []
        self._retry_policy: RetryPolicy = retry_policy or RetryPolicy()

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._retry_policy

    @retry_policy.setter
    def retry_policy(self, policy: RetryPolicy) -> None:
        if not isinstance(policy, RetryPolicy):
            raise TypeError("retry_policy must be a RetryPolicy")
        self._retry_policy = policy

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Add (or replace) a job, preserving first-seen FIFO position."""
        job = Job(id=job_id, data=data, priority=priority)
        if job_id not in self._jobs:
            self._order.append(job_id)
        self._jobs[job_id] = job

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Highest priority job's ``(id, data)``; FIFO within equal priority."""
        if not self._order:
            return None
        job_id = sorted(self._order, key=lambda jid: -self._jobs[jid].priority)[0]
        job = self._jobs[job_id]
        return job.id, job.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor(job.data)`` under the composed retry policy."""
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self._retry_policy.run(processor, job.data)
        job.retries = max(0, attempts - 1)
        return success

    def remove_job(self, job_id: str) -> Optional[Job]:
        if job_id not in self._jobs:
            return None
        self._order.remove(job_id)
        return self._jobs.pop(job_id)

    def pending_ids(self) -> List[str]:
        """Job ids ordered by the sequence ``get_next_job`` would consume."""
        return sorted(self._order, key=lambda jid: -self._jobs[jid].priority)

    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"JobQueue(size={len(self._jobs)}, policy={self._retry_policy!r})"