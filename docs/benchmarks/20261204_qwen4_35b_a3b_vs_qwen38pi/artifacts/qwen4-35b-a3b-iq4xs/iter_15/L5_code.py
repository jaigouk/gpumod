"""A small, composable job queue built from Job, RetryPolicy, and JobQueue."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

__all__ = ["Job", "RetryPolicy", "JobQueue"]


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0

    def as_tuple(self) -> Tuple[str, dict]:
        return (self.id, self.data)


class RetryPolicy:
    """Encapsulates retry-with-backoff (without actually sleeping)."""

    def __init__(self, max_attempts: int = 4) -> None:
        try:
            max_attempts = int(max_attempts)
        except (TypeError, ValueError):
            max_attempts = 4
        self.max_attempts: int = max_attempts if max_attempts >= 1 else 1
        self.last_error: Optional[BaseException] = None

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        """Call ``fn(data)``, retrying on any exception.

        Returns ``(success, attempts_made)``.
        """
        attempts = 0
        self.last_error = None
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
            except BaseException as exc:  # noqa: BLE001 - retry on any failure
                self.last_error = exc
                continue
            return (True, attempts)
        return (False, attempts)


class JobQueue:
    """Orchestrates :class:`Job` objects using a :class:`RetryPolicy`."""

    def __init__(
        self,
        retry_policy: Optional[RetryPolicy] = None,
        max_attempts: int = 4,
    ) -> None:
        self.retry_policy: RetryPolicy = (
            retry_policy if retry_policy is not None else RetryPolicy(max_attempts)
        )
        # Insertion-ordered dict -> stable FIFO within equal priority.
        self._jobs: Dict[str, Job] = {}

    # ------------------------------------------------------------------
    # Queue management
    # ------------------------------------------------------------------
    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def remove_job(self, job_id: str) -> bool:
        return self._jobs.pop(job_id, None) is not None

    def _next_job(self) -> Optional[Job]:
        best: Optional[Job] = None
        for job in self._jobs.values():
            if best is None or job.priority > best.priority:
                best = job
        return best

    def get_next_job(self) -> Tuple[str, dict] | None:
        job = self._next_job()
        return None if job is None else job.as_tuple()

    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs

    # ------------------------------------------------------------------
    # Processing (composed with RetryPolicy)
    # ------------------------------------------------------------------
    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries += max(0, attempts - 1)
        return success

    def process_next(self, processor: Callable) -> Optional[bool]:
        job = self._next_job()
        if job is None:
            return None
        return self.process_job(job.id, processor)

    def drain(self, processor: Callable) -> int:
        """Process every queued job once; returns the number of successes."""
        succeeded = 0
        for job_id in list(self._jobs.keys()):
            if self.process_job(job_id, processor):
                succeeded += 1
        return succeeded


def _demo() -> None:
    queue = JobQueue(RetryPolicy(max_attempts=3))
    queue.add_job("low", {"n": 1}, priority=1)
    queue.add_job("high", {"n": 2}, priority=5)
    queue.add_job("high2", {"n": 3}, priority=5)
    assert queue.get_next_job() == ("high", {"n": 2})

    calls = {"count": 0}

    def flaky(data: dict) -> bool:
        calls["count"] += 1
        if calls["count"] < 3:
            raise RuntimeError("boom")
        return True

    assert queue.process_job("low", flaky) is True
    assert queue.get_job("low").retries == 2  # type: ignore[union-attr]
    assert queue.process_job("missing", flaky) is False


if __name__ == "__main__":
    _demo()