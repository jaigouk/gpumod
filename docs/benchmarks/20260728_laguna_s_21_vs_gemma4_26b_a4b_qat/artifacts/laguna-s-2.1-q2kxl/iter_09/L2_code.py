import time
from collections import deque
from typing import Callable, Dict, Any

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.delays: Dict[str, list] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        max_retries = 3
        backoff_delays = [1, 2, 4]  # seconds for exponential backoff

        attempts = self.retry_counts.get(job_id, 0) + 1
        while attempts <= max_retries + 1:
            try:
                data = self.jobs[job_id]
                processor(data)
                return True
            except Exception:
                if attempts > max_retries:
                    return False
                next_delay = backoff_delays[attempts - 1]
                self.delays[job_id].append(next_delay)
                # Don't sleep, just record the delay
                attempts += 1
                self.retry_counts[job_id] = attempts

        return False