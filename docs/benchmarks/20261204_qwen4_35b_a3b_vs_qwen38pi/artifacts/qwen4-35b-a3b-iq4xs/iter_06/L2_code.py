"""JobQueue with retry support (standard library only)."""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict, List, Optional

MAX_ATTEMPTS = 4          # 1 initial attempt + 3 retries
BASE_DELAY = 1.0          # seconds, exponential: 1, 2, 4


class JobQueue:
    """A minimal job queue that stores job payloads and processes them with retries."""

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._recorded_delays: Dict[str, List[float]] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ jobs

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        with self._lock:
            self._jobs[job_id] = data
            self._retry_counts.setdefault(job_id, 0)
            self._recorded_delays.setdefault(job_id, [])

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._jobs.get(job_id)

    def job_ids(self) -> List[str]:
        with self._lock:
            return list(self._jobs)

    # ------------------------------------------------------------- metrics

    def retry_count(self, job_id: str) -> int:
        with self._lock:
            return self._retry_counts.get(job_id, 0)

    def recorded_delays(self, job_id: str) -> List[float]:
        with self._lock:
            return list(self._recorded_delays.get(job_id, []))

    @staticmethod
    def backoff_delay(attempt: int, base: float = BASE_DELAY) -> float:
        """Delay to apply after `attempt` failures (attempt is 1-based)."""
        return base * (2 ** (attempt - 1))

    # ---------------------------------------------------------- processing

    def process_job(self, job_id: str, processor: Callable,
                    sleeper: Optional[Callable[[float], None]] = None) -> bool:
        """
        Run `processor(data)` for `job_id`, retrying up to MAX_ATTEMPTS total times.

        Retries use exponential backoff (1s, 2s, 4s) which is recorded, not slept.
        Returns True on the first successful attempt, False if all attempts raise.
        """
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"unknown job_id: {job_id!r}")
            data = self._jobs[job_id]

        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                processor(data)
                return True
            except Exception:
                if attempt >= MAX_ATTEMPTS:
                    break
                delay = self.backoff_delay(attempt)
                with self._lock:
                    self._retry_counts[job_id] = attempt
                    self._recorded_delays[job_id].append(delay)
                if sleeper is not None:
                    sleeper(delay)

        return False

    def retry(self, job_id: str, processor: Callable) -> bool:
        """Alias for `process_job`."""
        return self.process_job(job_id, processor)