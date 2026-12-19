"""Job queue with bounded retry and recorded exponential backoff (stdlib only)."""

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

MAX_ATTEMPTS = 4
BASE_DELAY = 1.0


@dataclass
class Job:
    job_id: str
    data: Any
    attempts: int = 0
    retries: int = 0
    delays: List[float] = field(default_factory=list)
    success: Optional[bool] = None


class JobQueue:
    def __init__(
        self,
        max_attempts: int = MAX_ATTEMPTS,
        base_delay: float = BASE_DELAY,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.sleeper = sleeper
        self.jobs: Dict[str, Job] = {}
        self.retry_counts: Dict[str, int] = {}
        self.backoff_log: Dict[str, List[float]] = {}
        self.history: List[Dict[str, Any]] = []

    @property
    def backoff_schedule(self) -> List[float]:
        return [
            self.base_delay * (2 ** i) for i in range(max(self.max_attempts - 1, 0))
        ]

    def add_job(self, job_id: str, data: Any) -> Job:
        if job_id in self.jobs:
            raise ValueError(f"duplicate job_id: {job_id!r}")
        job = Job(job_id=job_id, data=data)
        self.jobs[job_id] = job
        self.retry_counts[job_id] = 0
        self.backoff_log[job_id] = []
        return job

    def get_job(self, job_id: str) -> Job:
        try:
            return self.jobs[job_id]
        except KeyError:
            raise KeyError(f"unknown job_id: {job_id!r}") from None

    def retry(self, job_id: str, processor: Callable) -> bool:
        job = self.get_job(job_id)
        job.success = None
        job.attempts = 0
        job.retries = 0
        job.delays = []
        self.retry_counts[job_id] = 0
        self.backoff_log[job_id] = []

        last_error: Optional[Exception] = None

        for attempt in range(1, self.max_attempts + 1):
            job.attempts = attempt
            try:
                processor(job.data)
            except Exception as exc:  # noqa: BLE001 - retry on any failure
                last_error = exc
                self.history.append(
                    {"job_id": job_id, "attempt": attempt, "outcome": "error", "error": repr(exc)}
                )
                if attempt == self.max_attempts:
                    break
                delay = self.base_delay * (2 ** (attempt - 1))
                job.retries = attempt
                job.delays.append(delay)
                self.retry_counts[job_id] += 1
                self.backoff_log[job_id].append(delay)
                continue

            job.success = True
            self.history.append(
                {"job_id": job_id, "attempt": attempt, "outcome": "success"}
            )
            return True

        job.success = False
        self.history.append(
            {
                "job_id": job_id,
                "attempt": job.attempts,
                "outcome": "failed",
                "error": repr(last_error) if last_error else None,
            }
        )
        return False

    def process_job(self, job_id: str, processor: Callable) -> bool:
        return self.retry(job_id, processor)

    def retry_count(self, job_id: str) -> int:
        return self.retry_counts.get(job_id, 0)

    def delays(self, job_id: str) -> List[float]:
        return list(self.backoff_log.get(job_id, []))