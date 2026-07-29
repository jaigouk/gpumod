import time
from typing import Callable, Dict

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.events = []

    def add_job(self, job_id: str, data: Dict):
        if job_id in self.jobs:
            raise ValueError("Job ID already exists")
        self.jobs[job_id] = data
        self.events.append(('added', time.time()))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            raise KeyError(f"Job {job_id} does not exist")
        data = self.jobs[job_id]
        backoff_delays = [1, 2, 4]
        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    delay = backoff_delays[attempt]
                    self.events.append(('backoff', job_id, delay))
        return False