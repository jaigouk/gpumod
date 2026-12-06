from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Encapsulates retry-with-backoff behaviour (no sleeping performed)."""

    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        """Call fn(data), retrying on exception up to max_attempts times.

        Returns (success, attempts_made).
        """
        attempts = 0
        last_error: Optional[BaseException] = None

        for attempts in range(1, self.max_attempts + 1):
            try:
                fn(data)
                return True, attempts
            except Exception as exc:  # noqa: BLE001 - retry on any failure
                last_error = exc
                self.backoff(attempts)

        self.last_error = last_error
        return False, attempts

    def backoff(self, attempt: int) -> float:
        """Exponential backoff delay (computed, but never slept)."""
        return float(2 ** (attempt - 1)) * 0.1


class JobQueue:
    """Orchestrates Jobs by delegating execution to a RetryPolicy."""

    def __init__(self, retry_policy: Optional[RetryPolicy] = None):
        self._jobs: list[Job] = []
        self._policy = retry_policy if retry_policy is not None else RetryPolicy()

    @property
    def retry_policy(self) -> RetryPolicy:
        return self._policy

    @property
    def jobs(self) -> list[Job]:
        return list(self._jobs)

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def __len__(self) -> int:
        return len(self._jobs)

    def get_next_job(self) -> tuple[str, dict] | None:
        """Highest priority first; FIFO within equal priority. Does not remove."""
        if not self._jobs:
            return None
        job = min(self._jobs, key=lambda j: -j.priority)
        return job.id, job.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = next((j for j in self._jobs if j.id == job_id), None)
        if job is None:
            raise KeyError(f"No such job: {job_id!r}")

        success, attempts = self._policy.run(processor, job.data)
        job.retries += attempts - 1

        if success:
            self._jobs.remove(job)
        return success