from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class Job:
    job_id: str
    data: Any = None
    attempts: int = 0
    retries: int = 0
    delays: List[float] = field(default_factory=list)
    succeeded: Optional[bool] = None
    last_error: Optional[BaseException] = None


class JobQueue:
    MAX_ATTEMPTS = 4
    BASE_DELAY = 1.0

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._jobs: Dict[str, Job] = {}
        self._order: List[str] = []
        self._clock = clock

    def add_job(self, job_id: str, data: Any) -> None:
        if job_id in self._jobs:
            raise KeyError(f"job already exists: {job_id!r}")
        self._jobs[job_id] = Job(job_id=job_id, data=data)
        self._order.append(job_id)

    def get_job(self, job_id: str) -> Job:
        try:
            return self._jobs[job_id]
        except KeyError:
            raise KeyError(f"unknown job: {job_id!r}") from None

    def job_ids(self) -> List[str]:
        return list(self._order)

    def retry_count(self, job_id: str) -> int:
        return self.get_job(job_id).retries

    def retry_delays(self, job_id: str) -> List[float]:
        return list(self.get_job(job_id).delays)

    def attempt_count(self, job_id: str) -> int:
        return self.get_job(job_id).attempts

    def reset_job(self, job_id: str) -> None:
        job = self.get_job(job_id)
        job.attempts = 0
        job.retries = 0
        job.delays = []
        job.succeeded = None
        job.last_error = None

    def _backoff(self, failed_attempt: int) -> float:
        return self.BASE_DELAY * (2 ** (failed_attempt - 1))

    def process_job(self, job_id: str, processor: Callable[[Any], Any]) -> bool:
        job = self.get_job(job_id)

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            job.attempts = attempt
            try:
                processor(job.data)
            except Exception as exc:
                job.last_error = exc
                job.retries = attempt
                if attempt < self.MAX_ATTEMPTS:
                    job.delays.append(self._backoff(attempt))
                continue

            job.succeeded = True
            return True

        job.succeeded = False
        return False