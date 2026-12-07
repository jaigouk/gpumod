"""Job queue with bounded, exponential-backoff retry (no real sleeping)."""

import sys
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple


class JobQueue:
    """Stores job payloads and processes them with retry support."""

    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BACKOFF_BASE = 1          # seconds: 1, 2, 4

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._attempts: Dict[str, int] = {}
        self._errors: Dict[str, str] = {}
        self._successes: Dict[str, int] = {}

    # ------------------------------------------------------------------
    # basic queue operations
    # ------------------------------------------------------------------
    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data
        self._retry_counts.setdefault(job_id, 0)
        self._delays.setdefault(job_id, [])
        self._attempts.setdefault(job_id, 0)

    def get_job(self, job_id: str) -> Dict[str, Any]:
        if job_id not in self._jobs:
            raise KeyError(job_id)
        return self._jobs[job_id]

    def remove_job(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)
        self._retry_counts.pop(job_id, None)
        self._delays.pop(job_id, None)
        self._attempts.pop(job_id, None)
        self._errors.pop(job_id, None)
        self._successes.pop(job_id, None)

    # ------------------------------------------------------------------
    # retry tracking
    # ------------------------------------------------------------------
    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def attempts(self, job_id: str) -> int:
        return self._attempts.get(job_id, 0)

    def last_error(self, job_id: str) -> Optional[str]:
        return self._errors.get(job_id)

    def last_exception(self, job_id: str) -> Optional[Tuple[type, BaseException, Any]]:
        """(type, value, traceback) of the most recent failure, if any."""
        return self._errors.get(("raw", job_id))  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # processing
    # ------------------------------------------------------------------
    def process_job(
        self,
        job_id: str,
        processor: Callable[[Dict[str, Any]], Any],
    ) -> bool:
        """Run `processor` on the job's data, retrying up to MAX_ATTEMPTS times.

        Delays are recorded (1s, 2s, 4s) rather than slept.
        Returns True on the first successful attempt, False if all attempts fail.
        """
        if job_id not in self._jobs:
            raise KeyError(job_id)

        data = self._jobs[job_id]

        self._retry_counts.setdefault(job_id, 0)
        self._delays.setdefault(job_id, [])
        self._attempts.setdefault(job_id, 0)

        result: Any = None
        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            self._attempts[job_id] = attempt
            try:
                result = processor(data)
            except Exception:
                exc_type, exc_value, exc_tb = sys.exc_info()
                self._errors[("raw", job_id)] = (exc_type, exc_value, exc_tb)
                self._errors[job_id] = "".join(
                    traceback.format_exception(exc_type, exc_value, exc_tb)
                )
                if attempt >= self.MAX_ATTEMPTS:
                    # No further retry: retry count stays at MAX_ATTEMPTS - 1.
                    self._retry_counts[job_id] = self.MAX_ATTEMPTS - 1
                    return False
                delay = self.BACKOFF_BASE * (2 ** (attempt - 1))
                self._delays[job_id].append(delay)
                self._retry_counts[job_id] = attempt
            else:
                self._successes[job_id] = attempt
                self._retry_counts.setdefault(job_id, 0)
                return True

        return False

    def process_all(self, processor: Callable[[Dict[str, Any]], Any]) -> Dict[str, bool]:
        return {job_id: self.process_job(job_id, processor) for job_id in list(self._jobs)}