from collections import defaultdict
from typing import Callable

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.retry_backoffs = defaultdict(list)  # Stores delays per job_id
        self.retry_counts = defaultdict(int)     # Stores retry counts per job_id

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    delay = 2 ** attempt  # exponential backoff delays: 1,2,4
                    self.retry_backoffs[job_id].append(delay)
                    self.retry_counts[job_id] += 1
        return False