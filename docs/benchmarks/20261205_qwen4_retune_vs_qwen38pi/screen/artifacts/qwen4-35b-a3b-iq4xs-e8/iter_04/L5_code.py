"""A small, composable job queue built from three standard-library classes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retry-with-backoff policy (no sleeping performed)."""

    def __init__(self, max_attempts: int = 4) -> None:
        if not isinstance(max_attempts, int):
            raise TypeError("max_attempts must be an integer")
        if max_attempts < 0:
            raise ValueError("max_attempts must be non-negative")
        self.max_attempts = max_attempts
        self.last_error: Optional[BaseException] = None

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
        """Call ``fn(data)`` repeatedly until it succeeds or attempts run out.

        Returns ``(success, attempts_made)``.
        """
        self.last_error = None
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
            except Exception as exc:  # noqa: BLE001 - policy retries anything
                self.last_error = exc
                continue
            return True, attempts
        return False, attempts

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"RetryPolicy(max_attempts={self.max_attempts!r})"


class JobQueue:
    """Priority queue of :class:`Job` objects, processed via a :class:`RetryPolicy`."""

    def __init__(
        self,
        retry_policy: Optional[RetryPolicy] = None,
        max_attempts: int = 4,
    ) -> None:
        if isinstance(retry_policy, int):  # tolerate JobQueue(3) style calls
            max_attempts, retry_policy = retry_policy, None
        self.retry_policy: RetryPolicy = retry_policy or RetryPolicy(
            max_attempts=max_attempts
        )
        self._jobs: Deque[Job] = deque()
        self._by_id: Dict[str, Job] = {}
        self.processed_count = 0

    # ------------------------------------------------------------------ jobs

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Append a job; duplicate ids replace the previously stored job."""
        self._by_id.pop(job_id, None)
        self._jobs = deque(j for j in self._jobs if j.id != job_id)
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs.append(job)
        self._by_id[job_id] = job

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._by_id.get(job_id)

    def remove_job(self, job_id: str) -> bool:
        job = self._by_id.pop(job_id, None)
        if job is None:
            return False
        self._jobs = deque(j for j in self._jobs if j.id != job_id)
        return True

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        """Pop and return the highest-priority job, FIFO within equal priority."""
        if not self._jobs:
            return None
        index = max(range(len(self._jobs)), key=lambda i: self._jobs[i].priority)
        job = self._jobs[index]
        self._jobs.remove(job)
        self._by_id.pop(job.id, None)
        return job.id, job.data

    def peek_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self._jobs:
            return None
        index = max(range(len(self._jobs)), key=lambda i: self._jobs[i].priority)
        job = self._jobs[index]
        return job.id, job.data

    # ------------------------------------------------------------- processing

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor`` for ``job_id`` under the composed RetryPolicy."""
        job = self._by_id.get(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = max(0, attempts - 1)
        if success:
            self.processed_count += 1
        return success

    def process_all(self, processor: Callable) -> Dict[str, bool]:
        results: Dict[str, bool] = {}
        while self._jobs:
            job_id, _ = self.get_next_job()
            assert job_id is not None
            results[job_id] = self.process_job(job_id, processor)
        return results

    # -------------------------------------------------------------- dunders

    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._by_id

    def __iter__(self):
        return iter(tuple(self._jobs))

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"JobQueue(pending={len(self._jobs)}, policy={self.retry_policy!r})"