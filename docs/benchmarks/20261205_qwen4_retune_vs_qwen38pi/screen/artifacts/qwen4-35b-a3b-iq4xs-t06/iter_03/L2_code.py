import time
from typing import Any, Callable, Dict, List, Optional

MAX_ATTEMPTS = 4
BACKOFF_DELAYS = (1.0, 2.0, 4.0)


def _no_sleep(_seconds: float) -> None:  # delays are recorded, never slept
    return None


class JobQueue:
    def __init__(self, sleeper: Callable[[float], None] = _no_sleep) -> None:
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_log: Dict[str, List[float]] = {}
        self._results: Dict[str, bool] = {}
        self._sleeper = sleeper

    # ------------------------------------------------------------------ #
    # queue management
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._backoff_log[job_id] = []
        self._results[job_id] = False

    def get_data(self, job_id: str) -> dict:
        return self._jobs[self._require(job_id)]

    def _require(self, job_id: str) -> str:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job_id: {job_id!r}")
        return job_id

    # ------------------------------------------------------------------ #
    # retry bookkeeping
    # ------------------------------------------------------------------ #
    def retry(self, job_id: str) -> int:
        """Number of retries recorded for a job (0 == succeeded first try)."""
        return self._retry_counts[self._require(job_id)]

    @property
    def retry_counts(self) -> Dict[str, int]:
        return dict(self._retry_counts)

    def backoff_delays(self, job_id: str) -> List[float]:
        """Delays that would have been slept, in order, for this job."""
        return list(self._backoff_log[self._require(job_id)])

    def result(self, job_id: str) -> bool:
        return self._results[self._require(job_id)]

    # ------------------------------------------------------------------ #
    # processing
    # ------------------------------------------------------------------ #
    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        data = self._jobs[self._require(job_id)]
        self._retry_counts[job_id] = 0
        self._backoff_log[job_id] = []

        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                processor(data)
            except Exception:
                if attempt == MAX_ATTEMPTS:
                    self._results[job_id] = False
                    return False
                delay = BACKOFF_DELAYS[attempt - 1]
                self._backoff_log[job_id].append(delay)
                self._retry_counts[job_id] += 1
                self._sleeper(delay)
            else:
                self._results[job_id] = True
                return True

        self._results[job_id] = False
        return False

    def process_all(self, processor: Callable[[dict], Any]) -> Dict[str, bool]:
        return {job_id: self.process_job(job_id, processor) for job_id in self._jobs}