from typing import Callable, Dict, List


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.retry_counts = {}
        self.retry_delays = {}

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        self.retry_counts.setdefault(job_id, 0)
        self.retry_delays.setdefault(job_id, [])

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    self.retry_counts[job_id] += 1
                    self.retry_delays[job_id].append(2 ** attempt)

        return False