from __future__ import annotations

import threading
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """Minimal job queue with retrying job processing.

    Delays are recorded as data rather than slept, so tests remain fast.
    """

    MAX_ATTEMPTS = 4  # 1 initial attempt + 3 retries
    BASE_DELAY = 1.0  # seconds; backoff doubles: 1, 2, 4

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, Any] = {}
        self._retry_counts: Dict[str, int] = {}
        self._recorded_delays: Dict[str, List[float]] = {}

    # -- queue management -------------------------------------------------

    def add_job(self, job_id: str, data: Any) -> None:
        with self._lock:
            self._jobs[job_id] = data

    def get_job(self, job_id: str) -> Any:
        with self._lock:
            return self._jobs.get(job_id)

    # -- processing -------------------------------------------------------

    def process_job(self, job_id: str, processor: Callable[[Any], Any]) -> bool:
        data = self.get_job(job_id)
        delays: List[float] = []
        retries = 0

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                processor(data)
            except Exception:
                retries += 1
                self._note_retry(job_id)
                if attempt == self.MAX_ATTEMPTS:
                    break
                delay = self.BASE_DELAY * (2 ** (attempt - 1))  # 1, 2, 4
                delays.append(delay)
                self._record_delay(job_id, delay)
            else:
                return True

        with self._lock:
            self._retry_counts[job_id] = retries
        return False

    # -- introspection ----------------------------------------------------

    def retry_count(self, job_id: str) -> int:
        with self._lock:
            return self._retry_counts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        with self._lock:
            return list(self._recorded_delays.get(job_id, []))

    def _note_retry(self, job_id: str) -> None:
        with self._lock:
            self._retry_counts[job_id] = self._retry_counts.get(job_id, 0) + 1

    def _record_delay(self, job_id: str, delay: float) -> None:
        with self._lock:
            self._recorded_delays.setdefault(job_id, []).append(delay)