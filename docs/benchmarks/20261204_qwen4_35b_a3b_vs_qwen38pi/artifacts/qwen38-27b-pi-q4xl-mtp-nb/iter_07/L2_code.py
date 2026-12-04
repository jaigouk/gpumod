import time
from typing import Any, Callable, Dict, List


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_delays: List[float] = []

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise ValueError(f"Job with id '{job_id}' not found")

        data = self._jobs[job_id]
        max_attempts = 4
        attempts = 0
        backoff_delays = [1, 2, 4]  # exponential backoff delays in seconds

        for attempt in range(max_attempts):
            attempts += 1
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    # Record the backoff delay without actually sleeping
                    self._backoff_delays.append(backoff_delays[attempt])
                    self._retry_counts[job_id] = attempts
                else:
                    self._retry_counts[job_id] = attempts

        return False