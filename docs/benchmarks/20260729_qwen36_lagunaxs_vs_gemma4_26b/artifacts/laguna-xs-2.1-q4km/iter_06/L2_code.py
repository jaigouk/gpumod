from typing import Callable
import time

class JobQueue:
    def __init__(self):
        self.jobs = {}  # Stores job_id -> data
        self.retry_delays = {}  # job_id -> list of delays applied between retries

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        if job_id not in self.retry_delays:
            self.retry_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        attempts_remaining = 4
        for attempt in range(attempts_remaining):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < attempts_remaining - 1:
                    delay = 2 ** attempt
                    self.retry_delays.setdefault(job_id, []).append(delay)
        return False