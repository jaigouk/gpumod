from typing import Callable, Dict, Any, List
from collections import defaultdict

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = defaultdict(int)
        self.job_backoffs: Dict[str, List[int]] = defaultdict(list)

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.job_backoffs[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs.get(job_id)
        if data is None:
            return False

        max_attempts = 4
        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    self.retry_counts[job_id] += 1
                    current_retries = self.retry_counts[job_id]
                    delay = 2 ** (current_retries - 1)
                    self.job_backoffs[job_id].append(delay)
        return False