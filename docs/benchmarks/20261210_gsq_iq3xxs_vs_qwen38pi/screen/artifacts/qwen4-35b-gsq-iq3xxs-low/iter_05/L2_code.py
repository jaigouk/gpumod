"""Job queue with retry support. Standard library only."""

import time
from typing import Any, Callable, Dict, List, Optional


class JobQueue:
    """Queue of jobs keyed by id, with retry/backoff tracking."""

    MAX_ATTEMPTS = 4
    BASE_DELAY = 1.0

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, List[float]] = {}
        self._sleeper: Callable[[float], Any] = time.sleep

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a str")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")
        self._jobs[job_id] = data
        self._retry_counts.setdefault(job_id, 0)
        self._delays.setdefault(job_id, [])

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        return self._jobs.get(job_id)

    def retry_count(self, job_id: str) -> int:
        return self._retry_counts.get(job_id, 0)

    def recorded_delays(self, job_id: str) -> List[float]:
        return list(self._delays.get(job_id, []))

    def _backoff_delay(self, attempt: int) -> float:
        """Delay before the retry following a failed attempt."""
        return self.BASE_DELAY * (2 ** (attempt - 1))

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], Any]) -> bool:
        if job_id not in self._jobs:
            raise KeyError(job_id)
        if not callable(processor):
            raise TypeError("processor must be callable")

        data = self._jobs[job_id]
        self._retry_counts[job_id] = 0
        self._delays[job_id] = []

        attempt = 0
        while True:
            attempt += 1
            try:
                processor(data)
                return True
            except Exception:
                if attempt >= self.MAX_ATTEMPTS:
                    return False
                delay = self._backoff_delay(attempt)
                self._retry_counts[job_id] = attempt
                self._delays[job_id].append(delay)
                self._sleeper(delay)