from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

__all__ = ["JobQueue", "JobRecord"]


@dataclass
class JobRecord:
    """Bookkeeping for a single job in the queue."""

    job_id: str
    data: Dict[str, Any]
    status: str = "queued"          # queued | running | retrying | succeeded | failed
    attempts: int = 0              # total attempts made (0 == never processed)
    retries: int = 0               # attempts made after the first one
    delays: List[float] = field(default_factory=list)   # recorded backoff, never slept
    errors: List[Exception] = field(default_factory=list)
    last_error: Optional[Exception] = None
    result: Any = None
    started_at: Optional[float] = None
    finished_at: Optional[float] = None

    @property
    def succeeded(self) -> bool:
        return self.status == "succeeded"

    @property
    def failed(self) -> bool:
        return self.status == "failed"

    @property
    def elapsed(self) -> Optional[float]:
        if self.started_at is None or self.finished_at is None:
            return None
        return self.finished_at - self.started_at


class JobQueue:
    """In-memory job queue with recorded exponential backoff retries.

    Delays are stored as data, never actually slept on.
    """

    MAX_ATTEMPTS = 4      # 1 initial attempt + 3 retries
    BACKOFF_BASE = 1.0    # -> 1s, 2s, 4s

    def __init__(
        self,
        max_attempts: int = MAX_ATTEMPTS,
        backoff_base: float = BACKOFF_BASE,
    ) -> None:
        self.max_attempts = max(1, int(max_attempts))
        self.backoff_base = float(backoff_base)
        self._jobs: Dict[str, JobRecord] = {}
        self._order: List[str] = []

    # ------------------------------------------------------------------ queue

    def add_job(self, job_id: str, data: Dict[str, Any]) -> JobRecord:
        record = self._jobs.get(job_id)
        if record is None:
            record = JobRecord(job_id=job_id, data=dict(data))
            self._jobs[job_id] = record
            self._order.append(job_id)
        else:
            record.data = dict(data)
        return record

    def get_job(self, job_id: str) -> JobRecord:
        try:
            return self._jobs[job_id]
        except KeyError:
            raise KeyError(f"unknown job_id: {job_id!r}") from None

    def jobs(self) -> List[JobRecord]:
        return [self._jobs[j] for j in self._order]

    def retry_count(self, job_id: str) -> int:
        return self._jobs[job_id].retries if job_id in self._jobs else 0

    def reset_job(self, job_id: str) -> JobRecord:
        record = self.get_job(job_id)
        record.status = "queued"
        record.attempts = 0
        record.retries = 0
        record.delays = []
        record.errors = []
        record.last_error = None
        record.result = None
        record.started_at = None
        record.finished_at = None
        return record

    def __contains__(self, job_id: object) -> bool:
        return job_id in self._jobs

    def __getitem__(self, job_id: str) -> JobRecord:
        return self.get_job(job_id)

    def __len__(self) -> int:
        return len(self._jobs)

    def __repr__(self) -> str:  # pragma: no cover
        return f"<JobQueue jobs={len(self._jobs)} max_attempts={self.max_attempts}>"

    # --------------------------------------------------------------- backoff

    def backoff_delay(self, retry_index: int) -> float:
        """Delay after failure number ``retry_index + 1``: 1.0, 2.0, 4.0, ..."""
        if retry_index < 0:
            raise ValueError("retry_index must be >= 0")
        return self.backoff_base * (2 ** retry_index)

    # ------------------------------------------------------------ processing

    def process_job(
        self,
        job_id: str,
        processor: Callable[[Dict[str, Any]], Any],
    ) -> bool:
        """Run ``processor`` on the job's data, retrying with backoff.

        Up to ``max_attempts`` total attempts (default 4: initial + 3 retries).
        Backoff delays (1s, 2s, 4s) are recorded on the job, never slept on.

        Returns True if any attempt succeeded, False if all attempts raised.
        """
        record = self.get_job(job_id)

        record.status = "running"
        record.attempts = 0
        record.retries = 0
        record.delays = []
        record.errors = []
        record.last_error = None
        record.result = None
        record.started_at = time.monotonic()
        record.finished_at = None

        for attempt in range(1, self.max_attempts + 1):
            record.attempts = attempt
            try:
                result = processor(record.data)
            except Exception as exc:
                record.errors.append(exc)
                record.last_error = exc
                if attempt < self.max_attempts:
                    record.status = "retrying"
                    record.retries = attempt - 1
                    record.delays.append(self.backoff_delay(attempt - 1))
                    continue
                record.status = "failed"
                record.retries = self.max_attempts - 1
                break

            record.result = result
            record.status = "succeeded"
            record.retries = attempt - 1
            record.finished_at = time.monotonic()
            return True

        record.finished_at = time.monotonic()
        return False