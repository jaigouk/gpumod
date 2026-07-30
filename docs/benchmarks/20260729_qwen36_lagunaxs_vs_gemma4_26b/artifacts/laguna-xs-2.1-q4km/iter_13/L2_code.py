from collections import defaultdict
from typing import Callable

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.retry_counts = defaultdict(int)
        self.recorded_delays = defaultdict(list)

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs.get(job_id)
        max_retries = 3  # initial attempt + 3 retries → total 4 attempts
        
        for attempt in range(4):
            try:
                processor(data)
                self.retry_counts[job_id] = 0  # Reset on success
                return True
            except Exception:
                if attempt < max_retries:
                    delay = 2 ** attempt  # 1, 2,4 for attempts 0,1,2 respectively
                    self.recorded_delays[job_id].append(delay)
                    self.retry_counts[job_id] +=1
        return False