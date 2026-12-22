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
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        backoff_delays = [1, 2, 4]

        for attempt in range(4):
            try:
                processor(data)
                self.retry_counts[job_id] = attempt
                return True
            except Exception:
                if attempt < 3:
                    self.retry_counts[job_id] = attempt + 1
                    self.retry_delays[job_id].append(backoff_delays[attempt])
                else:
                    self.retry_counts[job_id] = 3

        return False