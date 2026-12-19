import time
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """In-memory job queue with bounded, backoff-tracked retries."""

    MAX_ATTEMPTS = 4          # 1 initial attempt + 3 retries
    BACKOFF_BASE = 1.0        # delays: 1s, 2s, 4s (never actually slept)

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._retry_delays: Dict[str, List[float]] = {}
        self._attempts: Dict[str, int] = {}
        self._results: Dict[str, bool] = {}

    # ------------------------------------------------------------------ #
    # queue basics
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data
        self._retry_counts.setdefault(job_id, 0)
        self._retry_delays.setdefault(job_id, [])
        self._attempts.setdefault(job_id, 0)

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        return self._jobs.get(job_id)

    def remove_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        self._jobs.pop(job_id, None)
        self._retry_counts.pop(job_id, None)
        self._retry_delays.pop(job_id, None)
        self._attempts.pop(job_id, None)
        self._results.pop(job_id, None)
        return None

    def job_ids(self) -> List[str]:
        return list(self._jobs)

    # ------------------------------------------------------------------ #
    # retry bookkeeping (inspectable without sleeping)
    # ------------------------------------------------------------------ #
    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def retry_delays(self, job_id: str) -> List[float]:
        return list(self._retry_delays.get(job_id, []))

    def attempts(self, job_id: str) -> int:
        return self._attempts.get(job_id, 0)

    def result(self, job_id: str) -> Optional[bool]:
        return self._results.get(job_id)

    # ------------------------------------------------------------------ #
    # processing with retries
    # ------------------------------------------------------------------ #
    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self._jobs[job_id]
        last_error: Optional[BaseException] = None

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            self._attempts[job_id] = attempt
            try:
                processor(data)
            except Exception as exc:          # any failure -> retry
                last_error = exc
                if attempt < self.MAX_ATTEMPTS:
                    delay = self.BACKOFF_BASE * (2 ** (attempt - 1))  # 1, 2, 4
                    self._retry_delays[job_id].append(delay)
                    self._retry_counts[job_id] += 1
                    continue                  # recorded, never slept
                self._results[job_id] = False
                return False
            else:
                self._results[job_id] = True
                return True

        self._results[job_id] = False          # unreachable safety net
        return False