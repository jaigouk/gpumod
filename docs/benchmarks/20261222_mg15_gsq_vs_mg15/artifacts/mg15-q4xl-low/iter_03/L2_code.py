import time
from typing import Callable, Dict, Any, List


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.retry_delays: Dict[str, List[float]] = {}
        self.delays: Dict[str, List[float]] = self.retry_delays
        self.backoff_delays: Dict[str, List[float]] = self.retry_delays
        self.retry_history: Dict[str, List[float]] = self.retry_delays

    def add_job(self, job_id: str, data: Any) -> None:
        self.jobs[job_id] = data
        if job_id not in self.retry_counts:
            self.retry_counts[job_id] = 0
        if job_id not in self.retry_delays:
            self.retry_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        self.retry_counts[job_id] = 0
        self.retry_delays[job_id] = []

        for attempt in range(4):
            try:
                processor(data)
                self.retry_counts[job_id] = attempt
                return True
            except Exception:
                if attempt < 3:
                    delay = 2 ** attempt
                    self.retry_delays[job_id].append(delay)
                    self.retry_counts[job_id] = attempt + 1
                else:
                    self.retry_counts[job_id] = 3
                    return False