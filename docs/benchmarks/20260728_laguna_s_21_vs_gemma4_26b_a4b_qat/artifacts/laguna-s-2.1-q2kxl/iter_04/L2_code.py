import time
from typing import Callable, Dict, Tuple

class JobQueue:
    def __init__(self):
        self.jobs = {}  # job_id -> data
        self.retry_counts = {}  # job_id -> retry count
        self.delays = {}  # job_id -> list of delay timestamps

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        if job_id not in self.retry_counts:
            self.retry_counts[job_id] = 0
        if job_id not in self.delays:
            self.delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        max_attempts = 4  # initial + 3 retries
        retry_delays = [1, 2, 4]  # exponential backoff delays

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                self.retry_counts[job_id] = attempt + 1
                if attempt < len(retry_delays):
                    delay_time = retry_delays[attempt]
                    current_time = time.time()  # Record delay as data, not actual sleep
                    self.delays[job_id].append((current_time, delay_time))
        return False