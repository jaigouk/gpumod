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
            raise ValueError(f"Job {job_id} not found")

        data = self.jobs[job_id]
        max_attempts = 4
        delays = [1, 2, 4]

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    delay = delays[attempt]
                    self.backoff_delays.append(delay)
                    self.retry_counts[job_id] = attempt + 1
                else:
                    self.retry_counts[job_id] = max_attempts

        return False