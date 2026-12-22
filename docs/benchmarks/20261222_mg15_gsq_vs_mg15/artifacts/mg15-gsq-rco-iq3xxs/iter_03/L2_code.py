import time
from typing import Callable, Dict, Any, List


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.retry_counts: Dict[str, int] = {}
        self.recorded_delays: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]):
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.recorded_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        delays = [1, 2, 4]

        for attempt in range(4):
            try:
                processor(data)
                self.retry_counts[job_id] = attempt
                return True
            except Exception:
                self.retry_counts[job_id] = attempt + 1
                if attempt < 3:
                    self.recorded_delays.setdefault(job_id, []).append(delays[attempt])

        return False