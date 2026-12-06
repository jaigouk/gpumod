"""JobQueue with bounded retries and recorded (non-blocking) exponential backoff."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

MAX_ATTEMPTS = 4
BASE_DELAY = 1.0


class JobNotFoundError(KeyError):
    """Raised when a job_id has not been registered with the queue."""


@dataclass
class Job:
    job_id: str
    data: Dict[str, Any]
    attempts: int = 0
    retry_count: int = 0
    backoff_delays: List[float] = field(default_factory=list)
    succeeded: Optional[bool] = None
    last_error: Optional[BaseException] = None

    @property
    def exhausted(self) -> bool:
        return self.succeeded is False


class JobQueue:
    """A minimal in-memory job queue with retry support.

    Retries use exponential backoff (1s, 2s, 4s) but never actually sleep:
    the delays that *would* have been slept are recorded on the job and can be
    inspected via :meth:`backoff_delays`.
    """

    def __init__(
        self,
        max_attempts: int = MAX_ATTEMPTS,
        base_delay: float = BASE_DELAY,
        sleeper: Optional[Callable[[float], Any]] = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts
        self.base_delay = float(base_delay)
        self._sleeper = sleeper  # None => no sleeping, just recording
        self._jobs: Dict[str, Job] = {}
        self._order: List[str] = []

    # ------------------------------------------------------------------ jobs

    def add_job(self, job_id: str, data: Dict[str, Any]) -> Job:
        job = self._jobs.get(job_id)
        if job is None:
            job = Job(job_id=job_id, data=dict(data))
            self._jobs[job_id] = job
            self._order.append(job_id)
        else:
            job.data = dict(data)
            job.attempts = 0
            job.retry_count = 0
            job.backoff_delays = []
            job.succeeded = None
            job.last_error = None
        return job

    def get_job(self, job_id: str) -> Job:
        try:
            return self._jobs[job_id]
        except KeyError:
            raise JobNotFoundError(job_id) from None

    def remove_job(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)
        if job_id in self._order:
            self._order.remove(job_id)

    def job_ids(self) -> List[str]:
        return list(self._order)

    def __len__(self) -> int:
        return len(self._jobs)

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._jobs

    # -------------------------------------------------------------- retries

    def backoff_for(self, attempt: int) -> float:
        """Delay before the retry that follows a failed ``attempt`` (0-based)."""
        return self.base_delay * (2 ** attempt)

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        """Run ``processor`` on the job's data, retrying up to ``max_attempts`` times.

        Returns True on the first successful attempt, False if every attempt
        raised. Delays are recorded, never slept.
        """
        job = self.get_job(job_id)

        job.attempts = 0
        job.retry_count = 0
        job.backoff_delays = []
        job.succeeded = None
        job.last_error = None

        for attempt in range(self.max_attempts):
            job.attempts = attempt + 1
            try:
                processor(job.data)
            except Exception as exc:  # noqa: BLE001 - processor errors are retried
                job.last_error = exc
                if attempt < self.max_attempts - 1:
                    delay = self.backoff_for(attempt)
                    job.retry_count += 1
                    job.backoff_delays.append(delay)
                    self._wait(delay)
                    continue
                job.succeeded = False
                return False
            job.succeeded = True
            return True

        job.succeeded = False
        return False

    def retry_count(self, job_id: str) -> int:
        return self.get_job(job_id).retry_count

    def backoff_delays(self, job_id: str) -> List[float]:
        return list(self.get_job(job_id).backoff_delays)

    def _wait(self, delay: float) -> None:
        if self._sleeper is not None:
            self._sleeper(delay)


def _noop_sleep(seconds: float) -> None:  # pragma: no cover - convenience only
    return None