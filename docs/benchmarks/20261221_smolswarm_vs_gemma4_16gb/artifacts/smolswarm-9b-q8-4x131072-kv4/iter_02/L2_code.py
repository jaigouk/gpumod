import time
from typing import Dict, Callable, Optional

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict] = {}
        self.retry_counts: Dict[str, int] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        max_attempts = 4
        delays = [1, 2, 4]

        for attempt in range(max_attempts):
            if attempt > 0:
                # Record the backoff delay that would have been applied
                self.retry_counts[job_id] = attempt - 1

            try:
                data = self.jobs[job_id]
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    continue
                else:
                    self.retry_counts[job_id] = max_attempts - 1
                    return False