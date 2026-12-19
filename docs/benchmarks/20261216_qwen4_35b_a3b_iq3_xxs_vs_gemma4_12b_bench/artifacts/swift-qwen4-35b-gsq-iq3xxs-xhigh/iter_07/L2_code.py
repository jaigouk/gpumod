import threading
from typing import Any, Callable, Dict, List


class JobQueue:
    """Standard-library-only queue with retry + recorded exponential backoff."""

    MAX_ATTEMPTS = 4          # 1 initial attempt + 3 retries
    BASE_DELAY = 1            # seconds; delays are 1s, 2s, 4s (recorded, never slept)

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_log: Dict[str, List[float]] = {}

    # ------------------------------------------------------------------ api

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        with self._lock:
            self._jobs[job_id] = dict(data)
            self._retry_counts.setdefault(job_id, 0)
            self._backoff_log.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(job_id)
            data = self._jobs[job_id]
            self._retry_counts[job_id] = 0
            self._backoff_log[job_id] = []

        delays = self._scheduled_delays()
        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                processor(data)
                return True
            except Exception:
                if attempt == self.MAX_ATTEMPTS:
                    with self._lock:
                        self._retry_counts[job_id] = attempt - 1
                    return False
                delay = delays[attempt - 1]
                with self._lock:
                    self._retry_counts[job_id] = attempt
                    self._backoff_log[job_id].append(delay)
                # no sleep: the delay is recorded as data only
        return False

    # ------------------------------------------------------------ metadata

    def retry_count(self, job_id: str) -> int:
        with self._lock:
            return self._retry_counts.get(job_id, 0)

    def backoffs(self, job_id: str) -> List[float]:
        with self._lock:
            return list(self._backoff_log.get(job_id, []))

    def data(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            return dict(self._jobs.get(job_id, {}))

    # ------------------------------------------------------------ helpers

    def _scheduled_delays(self) -> List[float]:
        return [self.BASE_DELAY * 2 ** i for i in range(self.MAX_ATTEMPTS - 1)]