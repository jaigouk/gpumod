from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """A minimal in-memory job queue with recorded (non-blocking) retry backoff."""

    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BACKOFF_BASE = 1.0        # seconds, unit for exponential backoff

    def __init__(self) -> None:
        self._jobs: Dict[str, dict] = {}
        self._attempts: Dict[str, int] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._results: Dict[str, bool] = {}

    # ------------------------------------------------------------------ setup

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._attempts[job_id] = 0
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []
        self._results[job_id] = False

    # ------------------------------------------------------------- processing

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"Unknown job_id: {job_id!r}")

        data = self._jobs[job_id]
        delays: List[float] = []
        succeeded = False

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            self._attempts[job_id] = attempt
            try:
                processor(data)
            except Exception:
                if attempt < self.MAX_ATTEMPTS:
                    delay = self._backoff_delay(attempt)
                    delays.append(delay)
                    self._record_delay(delay)
            else:
                succeeded = True
                break

        self._retry_counts[job_id] = attempt - 1
        self._delays[job_id] = delays
        self._results[job_id] = succeeded
        return succeeded

    # --------------------------------------------------------------- backoff

    def _backoff_delay(self, attempt: int) -> float:
        """1s, 2s, 4s for failed attempts 1, 2, 3."""
        return self.BACKOFF_BASE * (2 ** (attempt - 1))

    def _record_delay(self, delay: float) -> None:
        # Delays are recorded as data, never actually slept on.
        pass

    # ------------------------------------------------------------- accessors

    def get_data(self, job_id: str) -> Optional[dict]:
        return self._jobs.get(job_id)

    def attempt_count(self, job_id: str) -> int:
        return self._attempts.get(job_id, 0)

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def recorded_delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def result(self, job_id: str) -> Optional[bool]:
        return self._results.get(job_id)