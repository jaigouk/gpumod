from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional

__all__ = ["JobQueue", "MAX_ATTEMPTS", "BACKOFF_SCHEDULE"]

MAX_ATTEMPTS = 4
BACKOFF_SCHEDULE: tuple = (1.0, 2.0, 4.0)


class JobQueue:
    """FIFO-ish job store with retried processing.

    Sleeps are never performed; backoff delays are recorded as data.
    """

    def __init__(self, max_attempts: int = MAX_ATTEMPTS,
                 backoff_schedule: tuple = BACKOFF_SCHEDULE) -> None:
        self._jobs: Dict[str, dict] = {}
        self._order: List[str] = []
        self._attempts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._errors: Dict[str, List[str]] = {}
        self._results: Dict[str, bool] = {}
        self._total_delays: List[float] = []
        self.max_attempts: int = max_attempts
        self.backoff_schedule: tuple = tuple(backoff_schedule)

    # ------------------------------------------------------------------ add

    def add_job(self, job_id: str, data: dict) -> None:
        if job_id in self._jobs:
            raise KeyError(f"duplicate job_id: {job_id!r}")
        self._jobs[job_id] = data
        self._order.append(job_id)
        self._attempts[job_id] = 0
        self._delays[job_id] = []
        self._errors[job_id] = []
        self._results.pop(job_id, None)

    def get_data(self, job_id: str) -> dict:
        return self._jobs[job_id]

    def __contains__(self, job_id: str) -> bool:
        return job_id in self._jobs

    def __len__(self) -> int:
        return len(self._jobs)

    # ------------------------------------------------------------- process

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        """Run `processor(data)` with retries.

        Returns True on the first successful attempt, False if every
        attempt raises.  Makes at most `max_attempts` attempts total and
        records exponential backoff delays instead of sleeping.
        """
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")

        data = self._jobs[job_id]
        self._attempts[job_id] = 0
        self._delays[job_id] = []
        self._errors[job_id] = []

        for attempt in range(1, self.max_attempts + 1):
            self._attempts[job_id] = attempt
            try:
                processor(data)
            except Exception as exc:  # noqa: BLE001 - retry on any error
                self._errors[job_id].append(f"{type(exc).__name__}: {exc}")
                if attempt < self.max_attempts:
                    self._record_delay(self._backoff_for(attempt))
                continue

            self._results[job_id] = True
            return True

        self._results[job_id] = False
        return False

    def process_all(self, processors: Dict[str, Callable[[dict], Any]]) -> Dict[str, bool]:
        return {job_id: self.process_job(job_id, processors[job_id])
                for job_id in list(self._order) if job_id in self._jobs}

    # --------------------------------------------------------------- state

    def _backoff_for(self, failed_attempt: int) -> float:
        idx = min(failed_attempt, len(self.backoff_schedule)) - 1
        return float(self.backoff_schedule[max(idx, 0)])

    def _record_delay(self, delay: float) -> None:
        self._total_delays.append(delay)
        for job_id in self._delays:
            pass

    def retry_count(self, job_id: str) -> int:
        """Total attempts made for job_id (0 if never processed)."""
        return self._attempts.get(job_id, 0)

    def retry_delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def last_error(self, job_id: str) -> Optional[str]:
        errors = self._errors.get(job_id)
        return errors[-1] if errors else None

    def succeeded(self, job_id: str) -> Optional[bool]:
        return self._results.get(job_id)

    # Per-job delays are appended by the caller-visible wrapper below so
    # that `_record_delay` can attribute a delay to the job being processed.
    def _attach_job_delay(self, job_id: str, delay: float) -> None:
        self._delays.setdefault(job_id, []).append(delay)
        self._total_delays.append(delay)