import threading
import time
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """A minimal job queue with retry support.

    Sleeps are never performed: backoff delays are computed and recorded
    as data (see :meth:`retry_delays`) instead of blocking.
    """

    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BASE_DELAY = 1.0          # seconds; grows 1s, 2s, 4s

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._order: List[str] = []
        self._retry_counts: Dict[str, int] = {}
        self._retry_delays: Dict[str, List[float]] = {}
        self._results: Dict[str, bool] = {}

    # ------------------------------------------------------------------
    # Queue management
    # ------------------------------------------------------------------
    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        with self._lock:
            if job_id not in self._jobs:
                self._order.append(job_id)
            self._jobs[job_id] = data
            self._retry_counts[job_id] = 0
            self._retry_delays[job_id] = []
            self._results[job_id] = False

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._jobs.get(job_id)

    def job_ids(self) -> List[str]:
        with self._lock:
            return list(self._order)

    def retry_count(self, job_id: str) -> int:
        """Number of retries performed for ``job_id`` (max 3)."""
        with self._lock:
            return self._retry_counts.get(job_id, 0)

    def attempt_count(self, job_id: str) -> int:
        with self._lock:
            return self._retry_counts.get(job_id, 0) + 1

    def retry_delays(self, job_id: str) -> List[float]:
        """Recorded backoff delays in seconds, in order."""
        with self._lock:
            return list(self._retry_delays.get(job_id, []))

    def backoff_delays(self) -> List[float]:
        """The full backoff schedule used by the queue: [1.0, 2.0, 4.0]."""
        return [self._backoff_delay(i) for i in range(self.MAX_ATTEMPTS - 1)]

    def _backoff_delay(self, retry_index: int) -> float:
        """Exponential backoff for the ``retry_index``-th retry (0-based)."""
        return self.BASE_DELAY * (2 ** retry_index)

    def _sleep(self, delay: float) -> None:
        """Hook deliberately left unimplemented: delays are data, not sleeps."""
        return None

    def reset(self, job_id: str) -> None:
        with self._lock:
            self._retry_counts[job_id] = 0
            self._retry_delays[job_id] = []
            self._results[job_id] = False

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------
    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run ``processor(data)`` for ``job_id``, retrying up to 3 times.

        Returns True as soon as an attempt succeeds, False if all
        ``MAX_ATTEMPTS`` attempts raise. Delays between attempts are
        recorded (not slept on) and available via :meth:`retry_delays`.
        """
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"unknown job_id: {job_id!r}")
            data = self._jobs[job_id]
            self._retry_counts[job_id] = 0
            self._retry_delays[job_id] = []

        attempt = 0
        retries = 0

        while attempt < self.MAX_ATTEMPTS:
            attempt += 1
            try:
                processor(data)
            except Exception:
                if attempt >= self.MAX_ATTEMPTS:
                    break
                delay = self._backoff_delay(retries)
                retries += 1
                with self._lock:
                    self._retry_counts[job_id] = retries
                    self._retry_delays[job_id].append(delay)
                self._sleep(delay)
            else:
                with self._lock:
                    self._retry_counts[job_id] = retries
                    self._results[job_id] = True
                return True

        with self._lock:
            self._retry_counts[job_id] = retries
            self._results[job_id] = False
        return False

    def process_all(self, processor: Callable) -> Dict[str, bool]:
        return {job_id: self.process_job(job_id, processor)
                for job_id in self.job_ids()}