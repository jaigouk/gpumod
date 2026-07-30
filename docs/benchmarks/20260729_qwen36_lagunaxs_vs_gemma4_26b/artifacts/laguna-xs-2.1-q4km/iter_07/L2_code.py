from typing import Callable
from collections import defaultdict

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.backoff_records = defaultdict(list)

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable[[dict], bool]) -> bool:
        if job_id not in self.jobs:
            return False
        data = self.jobs[job_id]
        delays = [1, 2, 4]
        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < len(delays):
                    self.backoff_records[job_id].append(delays[attempt])
        return False