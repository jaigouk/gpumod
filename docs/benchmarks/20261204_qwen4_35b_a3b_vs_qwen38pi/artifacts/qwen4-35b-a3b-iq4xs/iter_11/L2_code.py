"""JobQueue with retry support (standard library only)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

MAX_ATTEMPTS = 4
BASE_DELAY = 1.0
BACKOFF_FACTOR = 2


class JobNotFoundError(KeyError):
    """Raised when a job_id is not present in the queue."""


@dataclass
class Job:
    job_id: str
    data: Dict[str, Any]
    attempts: int = 0
    retries: int = 0
    succeeded: bool = False
    delays: List[float] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


class JobQueue:
    def __init__(
        self,
        sleep: Optional[Callable[[float], None]] = None,
        max_attempts: int = MAX_ATTEMPTS,
        base_delay: float = BASE_DELAY,
    ) -> None:
        self._jobs: Dict[str, Job] = {}
        self._order: List[str] = []
        # No sleeping by default: delays are recorded as data only.
        self._sleep = sleep
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.scheduled_delays: Dict[str, List[float]] = {}

    # -- queue management -------------------------------------------------

    def add_job(self, job_id: str, data: Dict[str, Any]) -> Job:
        job = self._jobs.get(job_id)
        if job is None:
            job = Job(job_id=job_id, data=dict(data))
            self._jobs[job_id] = job
            self._order.append(job_id)
        else:
            job.data = dict(data)
            job.attempts = 0
            job.retries = 0
            job.succeeded = False
            job.delays = []
            job.errors = []
            self.scheduled_delays.pop(job_id, None)
        return job

    def remove_job(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)
        self.scheduled_delays.pop(job_id, None)
        if job_id in self._order:
            self._order.remove(job_id)

    def job_ids(self) -> List[str]:
        return list(self._order)

    def get(self, job_id: str) -> Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFoundError(f"unknown job_id: {job_id!r}")
        return job

    # -- retry helpers ----------------------------------------------------

    def backoff_delay(self, attempt: int) -> float:
        """Delay before the retry that follows `attempt` (1s, 2s, 4s)."""
        return self.base_delay * (BACKOFF_FACTOR ** (attempt - 1))

    def retry_count(self, job_id: str) -> int:
        return self.get(job_id).retries

    def recorded_delays(self, job_id: str) -> List[float]:
        return list(self.get(job_id).delays)

    # -- processing -------------------------------------------------------

    def process_job(
        self, job_id: str, processor: Callable[[Dict[str, Any]], Any]
    ) -> bool:
        """Run `processor(job.data)`, retrying failures with exponential backoff.

        At most `max_attempts` attempts total (initial + 3 retries).
        Delays are recorded rather than slept (unless a sleep callable is
        supplied at construction). Returns True on the first success,
        False if every attempt raised.
        """
        job = self.get(job_id)
        delays: List[float] = []

        for attempt in range(1, self.max_attempts + 1):
            job.attempts = attempt
            try:
                processor(job.data)
            except Exception as exc:  # any processor failure is retried
                job.errors.append(f"{type(exc).__name__}: {exc}")
                if attempt < self.max_attempts:
                    delay = self.backoff_delay(attempt)
                    job.delays.append(delay)
                    delays.append(delay)
                    job.retries += 1
                    if self._sleep is not None:
                        self._sleep(delay)
                continue

            job.succeeded = True
            self.scheduled_delays[job_id] = delays
            return True

        job.succeeded = False
        self.scheduled_delays[job_id] = delays
        return False