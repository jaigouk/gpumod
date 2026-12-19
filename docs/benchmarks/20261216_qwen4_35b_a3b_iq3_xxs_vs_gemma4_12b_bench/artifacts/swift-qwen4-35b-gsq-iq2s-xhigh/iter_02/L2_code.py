import threading
from collections import deque
from typing import Any, Callable, Dict, List

class JobQueue:
    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BACKOFF_BASE = 1.0        # seconds, scaled by powers of two

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._queue: "deque[str]" = deque()
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        with self._lock:
            self._jobs[job_id] = data
            self._retry_counts.setdefault(job_id, 0)
            self._delays.setdefault(job_id, [])
            self._queue.append(job_id)

    def retry(self, job_id: str) -> int:
        """Record one retry for job_id and return the new retry count."""
        with self._lock:
            count = self._retry_counts.get(job_id, 0) + 1
            self._retry_counts[job_id] = count
            return count

    def record_delay(self, job_id: str, delay: float) -> None:
        with self._lock:
            self._delays.setdefault(job_id, []).append(delay)

    def retry_count(self, job_id: str) -> int:
        with self._lock:
            return self._retry_counts.get(job_id, 0)

    def delays(self, job_id: str) -> List[float]:
        with self._lock:
            return list(self._delays.get(job_id, []))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self._jobs.get(job_id)
        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                processor(data)
            except Exception:
                if attempt >= self.MAX_ATTEMPTS:
                    return False
                self.retry(job_id)
                self.record_delay(job_id, self.BACKOFF_BASE * (2 ** (attempt - 1)))
            else:
                return True
        return False