import threading
import time
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """Queue of jobs with bounded retries and recorded (not executed) backoff."""

    MAX_ATTEMPTS = 4            # initial attempt + 3 retries
    BASE_BACKOFF = 1.0          # seconds; delays are 1, 2, 4

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._data: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_delays: Dict[str, List[float]] = {}
        self._attempts: Dict[str, int] = {}
        self._last_error: Dict[str, Optional[BaseException]] = {}

    # ------------------------------------------------------------------ API

    def add_job(self, job_id: str, data: dict) -> None:
        with self._lock:
            self._data[job_id] = dict(data)
            self._retry_counts[job_id] = 0
            self._backoff_delays[job_id] = []
            self._attempts[job_id] = 0
            self._last_error[job_id] = None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        with self._lock:
            data = self._data.setdefault(job_id, {})
            self._retry_counts.setdefault(job_id, 0)
            self._backoff_delays.setdefault(job_id, [])
            self._attempts.setdefault(job_id, 0)

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                result = processor(data)
            except Exception as exc:
                with self._lock:
                    self._attempts[job_id] = attempt
                    self._last_error[job_id] = exc
                    self._retry_counts[job_id] += 1
                if attempt < self.MAX_ATTEMPTS:
                    with self._lock:
                        self._backoff_delays[job_id].append(self._backoff_delay(attempt))
                continue

            with self._lock:
                self._attempts[job_id] = attempt
                self._last_error[job_id] = None
            return True

        return False

    # -------------------------------------------------------- introspection

    def retry_count(self, job_id: str) -> int:
        with self._lock:
            return self._retry_counts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        with self._lock:
            return list(self._backoff_delays.get(job_id, []))

    def attempts(self, job_id: str) -> int:
        with self._lock:
            return self._attempts.get(job_id, 0)

    def last_error(self, job_id: str) -> Optional[BaseException]:
        with self._lock:
            return self._last_error.get(job_id)

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    # -------------------------------------------------------------- helpers

    @staticmethod
    def _backoff_delay(failed_attempt: int) -> float:
        """Exponential backoff: 1s, 2s, 4s for failures 1, 2, 3."""
        return JobQueue.BASE_BACKOFF * (2 ** (failed_attempt - 1))