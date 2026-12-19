import time
from typing import Callable, Dict, Any


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.retry_counts: Dict[str, int] = {}
        self.backoff_delays: Dict[str, list] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        if job_id not in self.retry_counts:
            self.retry_counts[job_id] = 0
        if job_id not in self.backoff_delays:
            self.backoff_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            raise ValueError(f"Job with id '{job_id}' not found")

        data = self.jobs[job_id]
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
                # Record the backoff delay without actually sleeping
                delay = 2 ** (attempt - 1)  # 1s, 2s, 4s
                self.backoff_delays[job_id].append(delay)

        return False