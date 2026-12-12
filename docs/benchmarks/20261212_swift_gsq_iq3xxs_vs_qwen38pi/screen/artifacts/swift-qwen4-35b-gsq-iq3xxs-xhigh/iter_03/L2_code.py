"""A minimal in-memory job queue with recorded (non-blocking) retry backoff."""

import time
from typing import Any, Callable, Dict, List, Optional

__all__ = ["JobQueue"]


class JobQueue:
    """Stores jobs by id and runs them with bounded, exponentially backed-off retries.

    Delays are recorded, never slept: ``time.sleep`` is not called.
    """

    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BASE_DELAY = 1.0          # seconds: 1.0, 2.0, 4.0

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._attempts: Dict[str, int] = {}       # attempts made for this job (last run)
        self._delays: Dict[str, List[float]] = {} # backoff delays actually recorded
        self._errors: Dict[str, List[BaseException]] = {}

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        """Register a job and reset its retry bookkeeping."""
        self._jobs[job_id] = dict(data)
        self._attempts[job_id] = 0
        self._delays[job_id] = []
        self._errors[job_id] = []

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        """Run ``processor(data)``, retrying up to MAX_ATTEMPTS times.

        Returns True as soon as an attempt succeeds, False if all attempts raise.
        """
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")

        data = self._jobs[job_id]
        delays: List[float] = []
        errors: List[BaseException] = []

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                processor(data)
            except Exception as exc:                      # noqa: BLE001 - retry on anything
                errors.append(exc)
                if attempt < self.MAX_ATTEMPTS:
                    delay = self.BASE_DELAY * (2 ** (attempt - 1))
                    delays.append(delay)
            else:
                self._attempts[job_id] = attempt
                self._delays[job_id] = delays
                self._errors[job_id] = errors
                return True

        self._attempts[job_id] = self.MAX_ATTEMPTS
        self._delays[job_id] = delays
        self._errors[job_id] = errors
        return False

    # ---------------------------------------------------------- inspection

    def attempts(self, job_id: str) -> int:
        """Number of attempts made for the job in its most recent run."""
        return self._attempts[job_id]

    def retry_count(self, job_id: str) -> int:
        """Number of retries performed (attempts - 1)."""
        return max(0, self._attempts[job_id] - 1)

    def delays(self, job_id: str) -> List[float]:
        """Exponential backoff delays recorded for the job: [1.0, 2.0, 4.0]."""
        return list(self._delays[job_id])

    def errors(self, job_id: str) -> List[BaseException]:
        return list(self._errors[job_id])

    def job_ids(self) -> List[str]:
        return list(self._jobs)