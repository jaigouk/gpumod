import time
from typing import Callable, Any


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.retry_counts = {}
        self.backoff_delays = []

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        if job_id not in self.retry_counts:
            self.retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            raise ValueError(f"Job with id '{job_id}' not found")

        data = self.jobs[job_id]
        max_attempts = 4
        delays = [1, 2, 4]

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    self.retry_counts[job_id] += 1
                    self.backoff_delays.append(delays[attempt])
                else:
                    return False

        return False