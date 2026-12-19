import time
from typing import Callable, Dict, Any, List


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.delays: Dict[str, List[float]] = {}
        self.backoff_delays: Dict[str, List[float]] = self.delays
        self.retry_delays: Dict[str, List[float]] = self.delays

    def add_job(self, job_id: str, data: Any) -> None:
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.delays.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        self.retry_counts[job_id] = 0
        self.delays[job_id] = []

        delays = [1, 2, 4]

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt == 3:
                    return False
                self.retry_counts[job_id] += 1
                self.delays[job_id].append(delays[attempt])

        return False