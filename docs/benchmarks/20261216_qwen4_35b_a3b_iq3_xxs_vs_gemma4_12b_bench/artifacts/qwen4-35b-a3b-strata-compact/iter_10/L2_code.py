from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


class UnknownJobError(KeyError):
    """Raised when an operation references a job_id that was never added."""


@dataclass
class JobRecord:
    """Per-job bookkeeping for attempts, retries and recorded backoff delays."""

    job_id: str
    data: dict
    attempts: int = 0          # attempts made in the current batch
    retries: int = 0           # total retries observed (attempts - 1)
    backoff_delays: List[float] = field(default_factory=list)  # recorded, never slept on
    last_error: Optional[BaseException] = None
    succeeded: bool = False

    def snapshot(self) -> dict:
        return {
            "job_id": self.job_id,
            "attempts": self.attempts,
            "retries": self.retries,
            "backoff_delays": list(self.backoff_delays),
            "succeeded": self.succeeded,
            "last_error": repr(self.last_error) if self.last_error else None,
        }


class JobQueue:
    """In-memory job queue with retry support and exponential backoff tracking.

    Delays are *recorded as data* -- this class never calls time.sleep().
    """

    MAX_ATTEMPTS: int = 4          # initial attempt + 3 retries
    BACKOFF_BASE: float = 1.0      # seconds; delays are 1s, 2s, 4s

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._order: List[str] = []
        self._jobs: Dict[str, dict] = {}
        self._records: Dict[str, JobRecord] = {}
        self._processors: Dict[str, Callable[[dict], Any]] = {}

    # ------------------------------------------------------------------ #
    # Queue management
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: dict,
                processor: Optional[Callable[[dict], Any]] = None) -> None:
        with self._lock:
            if job_id not in self._jobs:
                self._order.append(job_id)
            self._jobs[job_id] = dict(data)
            record = self._records.setdefault(job_id, JobRecord(job_id=job_id, data=dict(data)))
            record.data = dict(data)
            record.attempts = 0
            record.retries = 0
            record.backoff_delays = []
            record.last_error = None
            record.succeeded = False
            if processor is not None:
                self._processors[job_id] = processor

    def get_job(self, job_id: str) -> dict:
        with self._lock:
            return dict(self._jobs.get(job_id, {}))

    def remove_job(self, job_id: str) -> None:
        with self._lock:
            self._jobs.pop(job_id, None)
            self._processors.pop(job_id, None)
            self._records.pop(job_id, None)
            if job_id in self._order:
                self._order.remove(job_id)

    def job_ids(self) -> List[str]:
        with self._lock:
            return list(self._order)

    # ------------------------------------------------------------------ #
    # Retry / processing
    # ------------------------------------------------------------------ #
    def backoff_delay(self, retry_index: int) -> float:
        """Exponential backoff for a 0-based retry index: 1s, 2s, 4s, ..."""
        if retry_index < 0:
            raise ValueError("retry_index must be non-negative")
        return self.BACKOFF_BASE * (2 ** retry_index)

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        """Run `processor(data)` with up to MAX_ATTEMPTS total attempts.

        Returns True on the first successful attempt, False if every attempt
        raises. Backoff delays are recorded on the job, not slept on.
        """
        with self._lock:
            if job_id not in self._records:
                raise UnknownJobError(f"unknown job_id: {job_id!r}")
            record = self._records[job_id]
            data = dict(self._jobs.get(job_id, record.data))
            self._processors[job_id] = processor

        return self._execute(record, data, processor, reset_batch=False)

    def retry(self, job_id: str, processor: Optional[Callable[[dict], Any]] = None) -> bool:
        """Re-attempt a previously processed job with a fresh attempt batch."""
        with self._lock:
            if job_id not in self._records:
                raise UnknownJobError(f"unknown job_id: {job_id!r}")
            record = self._records[job_id]
            data = dict(self._jobs.get(job_id, record.data))
            if processor is not None:
                self._processors[job_id] = processor
            effective = processor or self._processors.get(job_id)
        if effective is None:
            raise UnknownJobError(f"no processor recorded for job_id: {job_id!r}")
        return self._execute(record, data, effective, reset_batch=True)

    def _execute(self, record: JobRecord, data: dict,
                 processor: Callable[[dict], Any], reset_batch: bool) -> bool:
        with self._lock:
            if reset_batch:
                record.attempts = 0
        attempt = 0
        while attempt < self.MAX_ATTEMPTS:
            attempt += 1
            with self._lock:
                record.attempts = attempt
            try:
                processor(data)
            except Exception as exc:  # retry on any exception
                with self._lock:
                    record.last_error = exc
                    record.retries = attempt - 1
                    record.succeeded = False
                    if attempt < self.MAX_ATTEMPTS:
                        # delay before the next attempt: 1s, 2s, 4s
                        record.backoff_delays.append(self.backoff_delay(attempt - 1))
                        continue
                return False
            with self._lock:
                record.attempts = attempt
                record.retries = attempt - 1
                record.last_error = None
                record.succeeded = True
            return True
        return False

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    def retry_count(self, job_id: str) -> int:
        with self._lock:
            if job_id not in self._records:
                raise UnknownJobError(f"unknown job_id: {job_id!r}")
            return self._records[job_id].retries

    def backoffs(self, job_id: str) -> List[float]:
        with self._lock:
            if job_id not in self._records:
                raise UnknownJobError(f"unknown job_id: {job_id!r}")
            return list(self._records[job_id].backoff_delays)

    def snapshot(self, job_id: str) -> dict:
        with self._lock:
            if job_id not in self._records:
                raise UnknownJobError(f"unknown job_id: {job_id!r}")
            return self._records[job_id].snapshot()

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)