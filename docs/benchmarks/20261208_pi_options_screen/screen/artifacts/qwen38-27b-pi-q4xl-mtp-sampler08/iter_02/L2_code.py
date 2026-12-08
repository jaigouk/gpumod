import time
from typing import Callable, Any


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.retry_counts = {}
        self.backoff_delays = {}

    def add_job(self, job_id: str, data: Any) -> None:
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.backoff_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            raise ValueError(f"Job ID '{job_id}' not found in queue")

        data = self.jobs[job_id]
        max_attempts = 4
        attempt = 0
        delay = 1

        while attempt < max_attempts:
            try:
                processor(data)
                return True
            except Exception:
                attempt += 1
                if attempt < max_attempts:
                    self.backoff_delays[job_id].append(delay)
                    delay *= 2
                self.retry_counts[job_id] = attempt
        return False