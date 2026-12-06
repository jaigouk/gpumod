from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

MAX_ATTEMPTS = 4
BASE_DELAY = 1.0


@dataclass
class Job:
    job_id: str
    data: Dict[str, Any]
    status: str = "queued"
    attempts: int = 0
    retries: int = 0
    delays: List[float] = field(default_factory=list)
    result: Any = None
    last_error: Optional[BaseException] = None


class JobQueue:
    def __init__(
        self,
        max_attempts: int = MAX_ATTEMPTS,
        base_delay: float = BASE_DELAY,
        sleeper: Optional[Callable[[float], None]] = None,
    ) -> None:
        self._jobs: Dict[str, Job] = {}
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self._sleeper = sleeper  # defaults to None => delays are recorded, never slept
        self.delay_log: List[float] = []

    # ---- basic queue operations -------------------------------------------

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = Job(job_id=job_id, data=dict(data))

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._jobs

    # ---- retry logic ------------------------------------------------------

    def retry_delay(self, retry_number: int) -> float:
        """Exponential backoff for a 1-based retry number: 1s, 2s, 4s."""
        if retry_number < 1:
            raise ValueError("retry_number must be >= 1")
        return self.base_delay * (2 ** (retry_number - 1))

    def _sleep(self, delay: float) -> None:
        if self._sleeper is not None:
            self._sleeper(delay)

    def retry(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)

        while job.attempts < self.max_attempts:
            job.attempts += 1

            if job.attempts > 1:
                delay = self.retry_delay(job.attempts - 1)
                job.delays.append(delay)
                self.delay_log.append(delay)
                self._sleep(delay)

            try:
                job.result = processor(job.data)
                job.status = "succeeded"
                return True
            except Exception as exc:  # noqa: BLE001 - any processor failure retries
                job.last_error = exc
                job.status = "retrying" if job.attempts < self.max_attempts else "failed"
            finally:
                job.retries = job.attempts - 1

        job.retries = job.attempts - 1
        job.status = "failed"
        return False

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        """Process a job, retrying up to max_attempts times with recorded backoff.

        Returns True on the first successful attempt, False if every attempt raised.
        """
        return self.retry(job_id, processor)

    def retry_count(self, job_id: str) -> int:
        job = self._jobs.get(job_id)
        return job.retries if job is not None else 0

    def recorded_delays(self, job_id: str) -> List[float]:
        job = self._jobs.get(job_id)
        return list(job.delays) if job is not None else []