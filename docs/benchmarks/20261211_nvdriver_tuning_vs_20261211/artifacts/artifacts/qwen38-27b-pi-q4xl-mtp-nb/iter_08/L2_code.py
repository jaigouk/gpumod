import time
from typing import Callable, Dict, Any


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._retry_counts: Dict[str, int] = {}
        self._delays: Dict[str, list] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data
        if job_id not in self._retry_counts:
            self._retry_counts[job_id] = 0
        if job_id not in self._delays:
            self._delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise ValueError(f"Job with id '{job_id}' does not exist")

        data = self._jobs[job_id]
        max_attempts = 4
        attempt = 0

        while attempt < max_attempts:
            try:
                processor(data)
                return True
            except Exception:
                attempt += 1
                if attempt < max_attempts:
                    delay = 2 ** (attempt - 1)
                    self._retry_counts[job_id] = attempt
                    self._delays[job_id].append(delay)
                    # Do not actually sleep, just record the delay

        return False