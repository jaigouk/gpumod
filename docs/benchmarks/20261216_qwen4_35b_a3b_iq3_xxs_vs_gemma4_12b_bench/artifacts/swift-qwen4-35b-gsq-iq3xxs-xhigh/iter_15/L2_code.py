import time
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """Simple job queue with bounded retries and recorded exponential backoff."""

    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BACKOFF_BASE = 1.0        # delays: 1s, 2s, 4s

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_delays: Dict[str, List[float]] = {}
        self._results: Dict[str, bool] = {}

    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = dict(data)
        self._retry_counts[job_id] = 0
        self._backoff_delays[job_id] = []
        self._results.pop(job_id, None)

    # ------------------------------------------------------------------ #
    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")

        data = self._jobs[job_id]
        self._retry_counts[job_id] = 0
        self._backoff_delays[job_id] = []

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                processor(data)
            except Exception:
                if attempt == self.MAX_ATTEMPTS:
                    self._results[job_id] = False
                    return False
                delay = self.BACKOFF_BASE * (2 ** (attempt - 1))   # 1.0, 2.0, 4.0
                self._retry_counts[job_id] += 1
                self._backoff_delays[job_id].append(delay)
                self._wait(delay)          # recorded only, never actually sleeps
            else:
                self._results[job_id] = True
                return True

        self._results[job_id] = False      # unreachable
        return False

    # ------------------------------------------------------------------ #
    def _wait(self, delay: float) -> None:
        """No sleeping: the intended delay is stored as data."""
        return None

    # ------------------------------------------------------------------ #
    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        return list(self._backoff_delays.get(job_id, []))

    def result(self, job_id: str) -> Optional[bool]:
        return self._results.get(job_id)