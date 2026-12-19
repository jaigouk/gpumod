from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

MAX_ATTEMPTS = 4
BASE_BACKOFF = 1.0


@dataclass
class Job:
    job_id: str
    data: Any
    attempts: int = 0
    retries: int = 0
    delays: List[float] = field(default_factory=list)
    backoff_schedule: List[float] = field(default_factory=list)
    history: List[bool] = field(default_factory=list)
    errors: List[BaseException] = field(default_factory=list)
    last_error: Optional[BaseException] = None
    succeeded: Optional[bool] = None
    started_at: float = field(default_factory=time.monotonic)
    finished_at: Optional[float] = None


class JobQueue:
    def __init__(
        self,
        max_attempts: int = MAX_ATTEMPTS,
        base_backoff: float = BASE_BACKOFF,
    ) -> None:
        self.max_attempts = max(1, int(max_attempts))
        self.base_backoff = float(base_backoff)
        self._jobs: Dict[str, Job] = {}

    def add_job(self, job_id: str, data: Any) -> None:
        self._jobs[job_id] = Job(job_id=job_id, data=data)

    def get(self, job_id: str) -> Job:
        try:
            return self._jobs[job_id]
        except KeyError:
            raise KeyError(f"unknown job_id: {job_id!r}") from None

    def retry_delay(self, job: Job, retry_index: int) -> float:
        """Record (never sleep) the exponential backoff for the given retry."""
        delay = self.base_backoff * (2 ** retry_index)
        job.retries += 1
        job.delays.append(delay)
        job.backoff_schedule.append(delay)
        return delay

    def retry(self, job_id: str, processor: Callable[[Any], Any]) -> bool:
        """Re-attempt an already-registered job with one fresh attempt budget."""
        job = self.get(job_id)
        job.attempts = 0
        job.retries = 0
        job.delays = []
        job.backoff_schedule = []
        job.history = []
        job.errors = []
        job.last_error = None
        job.succeeded = None
        return self.process_job(job_id, processor)

    def process_job(self, job_id: str, processor: Callable[[Any], Any]) -> bool:
        job = self.get(job_id)
        job.attempts = 0
        job.retries = 0
        job.delays = []
        job.backoff_schedule = []
        job.history = []
        job.errors = []
        job.last_error = None

        for attempt in range(self.max_attempts):
            job.attempts += 1
            try:
                processor(job.data)
            except Exception as exc:  # noqa: BLE001 - any processor failure retries
                job.last_error = exc
                job.errors.append(exc)
                job.history.append(False)
                if attempt < self.max_attempts - 1:
                    self.retry_delay(job, attempt)
                continue
            job.succeeded = True
            job.history.append(True)
            job.finished_at = time.monotonic()
            return True

        job.succeeded = False
        job.finished_at = time.monotonic()
        return False

    def retry_count(self, job_id: str) -> int:
        return self.get(job_id).retries

    def delays(self, job_id: str) -> List[float]:
        return list(self.get(job_id).delays)

    def attempts(self, job_id: str) -> int:
        return self.get(job_id).attempts

    def stats(self) -> Dict[str, Dict[str, Any]]:
        return {
            job_id: {
                "attempts": job.attempts,
                "retries": job.retries,
                "delays": list(job.delays),
                "succeeded": job.succeeded,
            }
            for job_id, job in self._jobs.items()
        }