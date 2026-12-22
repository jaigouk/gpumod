import time
from collections import defaultdict
from typing import Dict, Callable, Any, Optional


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.retry_counts: Dict[str, int] = defaultdict(int)

    def add_job(self, job_id: str, data: Dict[str, Any]) -> bool:
        if job_id in self.jobs:
            return False
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        return True

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        max_attempts = 4
        delays = [1, 2, 4]

        for attempt in range(max_attempts):
            try:
                processor(self.jobs[job_id])
                self.retry_counts[job_id] = attempt  # Track how many times we retried (0 if first try succeeded)
                return True
            except Exception:
                if attempt < len(delays):
                    self.retry_counts[job_id] += 1
                    # Record the delay that would have been taken (do not sleep)
                    time.sleep(delays[attempt])