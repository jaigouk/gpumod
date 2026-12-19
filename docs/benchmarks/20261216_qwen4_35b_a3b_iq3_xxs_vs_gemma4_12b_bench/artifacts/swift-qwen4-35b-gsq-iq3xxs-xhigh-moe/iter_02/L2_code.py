"""Standard-library-only job queue with retry/backoff bookkeeping."""

import time
from typing import Any, Callable, Dict, List


class JobQueue:
    """A queue of jobs with a retry-aware processing method.

    Retries are never actually slept on: delays are computed and recorded
    so tests can assert on them. Real sleeping stays in the ``time`` import
    for callers who want to opt in via ``sleep=True``.
    """

    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BACKOFF_BASE = 1.0        # 1s, 2s, 4s
    BACKOFF_FACTOR = 2.0

    def __init__(self) -> None:
        self._jobs: Dict[str, Any] = {}
        self._attempt_counts: Dict[str, int] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}

    # ------------------------------------------------------------------
    # Enqueue
    # ------------------------------------------------------------------
    def add_job(self, job_id: str, data: Any) -> None:
        self._jobs[job_id] = data
        self._attempt_counts[job_id] = 0
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []

    def has_job(self, job_id: str) -> bool:
        return job_id in self._jobs

    # ------------------------------------------------------------------
    # Processing with retry
    # ------------------------------------------------------------------
    def process_job(self, job_id: str, processor: Callable, sleep: bool = False) -> bool:
        """Run ``processor(data)`` with up to MAX_ATTEMPTS total attempts.

        Returns True as soon as an attempt succeeds, False if every attempt
        raises. Failed attempts append an exponential backoff delay
        (1s, 2s, 4s) to the recorded delay log for that job.
        """
        if job_id not in self._jobs:
            raise KeyError(job_id)

        data = self._jobs[job_id]
        delays = self._delays[job_id]
        attempt = 0

        while attempt < self.MAX_ATTEMPTS:
            attempt += 1
            self._attempt_counts[job_id] = attempt
            try:
                processor(data)
            except Exception:
                if attempt >= self.MAX_ATTEMPTS:
                    break
                delay = self._backoff_delay(attempt)
                delays.append(delay)
                self._retry_counts[job_id] += 1
                if sleep:
                    time.sleep(delay)
                continue

            return True

        return False

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    def backoff_delay(self, attempt: int) -> float:
        """Delay to wait after ``attempt`` (1-based) failed, i.e. 1, 2, 4."""
        return self.BACKOFF_BASE * (self.BACKOFF_FACTOR ** (attempt - 1))

    def _backoff_delay(self, attempt: int) -> float:
        return self.backoff_delay(attempt)

    def attempt_count(self, job_id: str) -> int:
        return self._attempt_counts.get(job_id, 0)

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))