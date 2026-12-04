"""JobQueue with bounded retry / exponential backoff (no real sleeping)."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class JobRecord:
    job_id: str
    data: dict
    attempts: int = 0
    retries: int = 0
    succeeded: Optional[bool] = None
    backoff_delays: List[float] = field(default_factory=list)
    errors: List[BaseException] = field(default_factory=list)


class JobQueue:
    MAX_ATTEMPTS = 4                      # 1 initial attempt + 3 retries
    BACKOFF_DELAYS = (1.0, 2.0, 4.0)     # exponential backoff, in seconds

    def __init__(self, sleeper: Optional[Callable[[float], None]] = None) -> None:
        self._jobs: Dict[str, JobRecord] = {}
        self._lock = threading.RLock()
        # Delays are recorded as data, never actually slept by default.
        self._sleeper = sleeper  # None => no sleeping

    # ------------------------------------------------------------------ #
    # queue management
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: dict) -> JobRecord:
        with self._lock:
            record = JobRecord(job_id=job_id, data=data)
            self._jobs[job_id] = record
            return record

    def get_job(self, job_id: str) -> JobRecord:
        with self._lock:
            try:
                return self._jobs[job_id]
            except KeyError:
                raise KeyError(f"unknown job_id: {job_id!r}") from None

    def job_ids(self) -> List[str]:
        with self._lock:
            return list(self._jobs)

    # ------------------------------------------------------------------ #
    # introspection
    # ------------------------------------------------------------------ #
    def retry_count(self, job_id: str) -> int:
        return self.get_job(job_id).retries

    def backoff_delays(self, job_id: str) -> List[float]:
        return list(self.get_job(job_id).backoff_delays)

    def attempt_count(self, job_id: str) -> int:
        return self.get_job(job_id).attempts

    def last_error(self, job_id: str) -> Optional[BaseException]:
        errors = self.get_job(job_id).errors
        return errors[-1] if errors else None

    # ------------------------------------------------------------------ #
    # processing
    # ------------------------------------------------------------------ #
    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        """Run `processor(data)`; on any exception retry up to MAX_ATTEMPTS
        total attempts with recorded exponential backoff. Returns True on the
        first success, False if every attempt raised."""
        with self._lock:
            data = self.get_job(job_id).data

        with self._lock:
            record = self._jobs[job_id]
            record.attempts = 0
            record.retries = 0
            record.succeeded = None
            record.backoff_delays = []
            record.errors = []

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            with self._lock:
                record.attempts = attempt

            try:
                processor(data)
            except BaseException as exc:  # noqa: BLE001 - any failure retries
                with self._lock:
                    record.errors.append(exc)
                if attempt == self.MAX_ATTEMPTS:
                    with self._lock:
                        record.retries = self.MAX_ATTEMPTS - 1
                        record.succeeded = False
                    return False

                delay = self.BACKOFF_DELAYS[attempt - 1]
                with self._lock:
                    record.retries = attempt
                    record.backoff_delays.append(delay)

                if self._sleeper is not None:
                    self._sleeper(delay)
            else:
                with self._lock:
                    record.succeeded = True
                return True

        return False