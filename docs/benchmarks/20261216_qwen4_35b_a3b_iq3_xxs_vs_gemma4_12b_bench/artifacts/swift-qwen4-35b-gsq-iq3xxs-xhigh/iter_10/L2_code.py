from __future__ import annotations

from typing import Any, Callable, Dict, List

__all__ = ["JobQueue"]


class JobQueue:
    """Minimal FIFO-ish job queue with retry support."""

    MAX_ATTEMPTS = 4          # initial attempt + 3 retries
    BASE_DELAY = 1.0          # seconds; exponential: 1, 2, 4

    def __init__(self) -> None:
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_log: Dict[str, List[float]] = {}
        self._results: Dict[str, bool] = {}
        self._attempts: Dict[str, int] = {}

    # --- queue API ---------------------------------------------------
    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._backoff_log[job_id] = []
        self._attempts[job_id] = 0
        self._results.pop(job_id, None)

    def get_job(self, job_id: str) -> dict:
        return self._jobs[job_id]

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def backoff_delays(self, job_id: str) -> List[float]:
        return list(self._backoff_log.get(job_id, ()))

    def attempts(self, job_id: str) -> int:
        return self._attempts.get(job_id, 0)

    def result(self, job_id: str) -> Any:
        return self._results.get(job_id)

    # --- retrying processing -----------------------------------------
    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"unknown job: {job_id!r}")

        data = self._jobs[job_id]
        self._retry_counts[job_id] = 0
        self._backoff_log[job_id] = []
        self._attempts[job_id] = 0
        self._results.pop(job_id, None)

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            self._attempts[job_id] = attempt
            try:
                processor(data)
            except Exception:
                if attempt >= self.MAX_ATTEMPTS:
                    break
                delay = self.BASE_DELAY * (2 ** (attempt - 1))
                self._retry_counts[job_id] = attempt
                self._backoff_log[job_id].append(delay)
                # recorded, not slept
            else:
                self._results[job_id] = True
                return True

        self._results[job_id] = False
        return False