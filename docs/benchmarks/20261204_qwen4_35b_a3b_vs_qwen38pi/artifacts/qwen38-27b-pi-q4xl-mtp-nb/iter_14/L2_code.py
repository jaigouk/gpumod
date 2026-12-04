import time
from typing import Callable, Any, Dict


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._backoff_delays: Dict[str, list] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        if job_id not in self._retry_counts:
            self._retry_counts[job_id] = 0
        if job_id not in self._backoff_delays:
            self._backoff_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"Job '{job_id}' not found")

        data = self._jobs[job_id]
        max_attempts = 4
        attempts = 0
        success = False

        while attempts < max_attempts:
            try:
                processor(data)
                success = True
                break
            except Exception:
                attempts += 1
                if attempts < max_attempts:
                    delay = 2 ** (attempts - 1)
                    self._backoff_delays[job_id].append(delay)
                    self._retry_counts[job_id] = attempts

        return success