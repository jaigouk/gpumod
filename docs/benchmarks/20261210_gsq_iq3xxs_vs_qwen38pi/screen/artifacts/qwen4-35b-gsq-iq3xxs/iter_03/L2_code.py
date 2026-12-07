"""JobQueue: an in-memory job queue with bounded exponential-backoff retry."""

import threading
import time
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """In-memory FIFO job queue with a bounded, non-blocking retry policy."""

    MAX_ATTEMPTS = 4          # 1 initial attempt + 3 retries
    BASE_DELAY = 1.0          # first backoff delay in seconds -> 1, 2, 4

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._data: Dict[str, Dict[str, Any]] = {}
        self._attempts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._errors: Dict[str, int] = {}

    # ------------------------------------------------------------------ queue

    def add_job(self, job_id: str, data: Dict[str, Any]) -> bool:
        with self._lock:
            if job_id in self._data:
                return False
            self._data[job_id] = dict(data)
            self._attempts[job_id] = 0
            self._delays[job_id] = []
            self._errors[job_id] = 0
            return True

    def has_job(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._data

    def get_data(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            data = self._data.get(job_id)
            return dict(data) if data is not None else None

    def remove_job(self, job_id: str) -> bool:
        with self._lock:
            if job_id not in self._data:
                return False
            del self._data[job_id]
            self._attempts.pop(job_id, None)
            self._delays.pop(job_id, None)
            self._errors.pop(job_id, None)
            return True

    def reset_job(self, job_id: str) -> bool:
        with self._lock:
            if job_id not in self._data:
                return False
            self._attempts[job_id] = 0
            self._delays[job_id] = []
            self._errors[job_id] = 0
            return True

    # ------------------------------------------------------------- telemetry

    def attempts(self, job_id: str) -> int:
        with self._lock:
            return self._attempts.get(job_id, 0)

    def retry_count(self, job_id: str) -> int:
        with self._lock:
            return max(0, self._attempts.get(job_id, 0) - 1)

    def backoff_delays(self, job_id: str) -> List[float]:
        with self._lock:
            return list(self._delays.get(job_id, []))

    def error_count(self, job_id: str) -> int:
        with self._lock:
            return self._errors.get(job_id, 0)

    def last_error(self, job_id: str) -> Optional[BaseException]:
        with self._lock:
            return self._last_error.get(job_id) if hasattr(self, "_last_error") else None

    # --------------------------------------------------------------- retrying

    def _delay_for(self, attempt: int) -> float:
        """Exponential backoff: attempt 1 -> 1s, 2 -> 2s, 3 -> 4s."""
        return self.BASE_DELAY * (2 ** (attempt - 1))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor(data)`, retrying up to MAX_ATTEMPTS total tries.

        Backoff delays are recorded as data, never actually slept.
        Returns True on the first successful attempt, False if every attempt
        raised.
        """
        with self._lock:
            if job_id not in self._data:
                raise KeyError(f"unknown job_id: {job_id!r}")
            data = self._data[job_id]
            self._attempts[job_id] = 0
            delays: List[float] = []
            self._delays[job_id] = delays
            self._errors[job_id] = 0

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            with self._lock:
                self._attempts[job_id] = attempt
            try:
                processor(data)
            except Exception:
                with self._lock:
                    self._errors[job_id] = self._errors.get(job_id, 0) + 1
                if attempt < self.MAX_ATTEMPTS:
                    delay = self._delay_for(attempt)
                    delays.append(delay)   # recorded, not slept
                continue
            return True

        return False