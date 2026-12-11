import time
from typing import Callable, Any


class JobQueue:
    def __init__(self):
        self._jobs = {}
        self._retry_counts = {}
        self._recorded_delays = []

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        if job_id not in self._retry_counts:
            self._retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise ValueError(f"Job with id '{job_id}' not found")

        data = self._jobs[job_id]
        max_attempts = 4
        attempt = 0

        while attempt < max_attempts:
            try:
                processor(data)
                return True
            except Exception:
                attempt += 1
                if attempt >= max_attempts:
                    break
                # Record the delay for this retry (exponential backoff: 1s, 2s, 4s)
                delay = 2 ** (attempt - 1)  # 1, 2, 4
                self._recorded_delays.append(delay)
                self._retry_counts[job_id] = attempt

        return False