from collections import defaultdict
from typing import Callable

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.retry_counts = defaultdict(int)
        self.failure_delays = defaultdict(list)

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs.get(job_id)
        if not data:
            return False  # or raise an error per your expectation

        max_attempts = 4
        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    backoff = 2 ** attempt
                    self.failure_delays[job_id].append(backoff)
                    self.retry_counts[job_id] += 1
        return False