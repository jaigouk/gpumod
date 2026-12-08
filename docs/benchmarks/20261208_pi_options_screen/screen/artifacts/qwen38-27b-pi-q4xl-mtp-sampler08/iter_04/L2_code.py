import time
from typing import Callable, Any, Dict, Optional


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, dict] = {}
        self._retry_counts: Dict[str, int] = {}
        self._recorded_delays: Dict[str, list] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0
        self._recorded_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise ValueError(f"Job {job_id} not found in queue")

        data = self._jobs[job_id]
        max_attempts = 4
        attempts = 0
        backoff_delays = [1, 2, 4]

        while attempts < max_attempts:
            attempts += 1
            try:
                processor(data)
                return True
            except Exception:
                if attempts < max_attempts:
                    # Record the backoff delay without actually sleeping
                    delay = backoff_delays[attempts - 1]
                    self._recorded_delays[job_id].append(delay)
                    self._retry_counts[job_id] = attempts - 1
                else:
                    self._retry_counts[job_id] = attempts - 1
                    break

        return False