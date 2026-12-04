from typing import Callable


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.retry_counts = {}
        self.delays = {}

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        backoff = [1, 2, 4]
        self.retry_counts[job_id] = 0
        self.delays[job_id] = []
        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    delay = backoff[attempt]
                    self.retry_counts[job_id] += 1
                    self.delays[job_id].append(delay)
        return False