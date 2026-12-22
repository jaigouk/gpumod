import time
from typing import Callable


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.retry_counts = {}
        self.retry_delays = {}
        self.delays = self.retry_delays

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.retry_delays.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs.get(job_id)
        delays = []
        retry_count = 0

        for attempt in range(4):
            try:
                processor(data)
                self.retry_counts[job_id] = retry_count
                self.retry_delays[job_id] = delays
                self.delays = self.retry_delays
                return True
            except Exception:
                if attempt < 3:
                    delay = 1 * (2 ** attempt)
                    delays.append(delay)
                    retry_count += 1

        self.retry_counts[job_id] = retry_count
        self.retry_delays[job_id] = delays
        self.delays = self.retry_delays
        return False