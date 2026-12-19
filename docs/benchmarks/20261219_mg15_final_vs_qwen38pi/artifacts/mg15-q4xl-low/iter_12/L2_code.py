from typing import Callable, Any, Dict, List


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.data: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.retries: Dict[str, int] = {}
        self.retry_delays: Dict[str, List[float]] = {}
        self.delays: List[float] = []
        self.backoff_delays: List[float] = []

    def add_job(self, job_id: str, data):
        self.jobs[job_id] = data
        self.data[job_id] = data
        self.retry_counts[job_id] = 0
        self.retries[job_id] = 0
        self.retry_delays[job_id] = []
        return job_id

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        backoff_delays = [1, 2, 4]

        self.retry_counts[job_id] = 0
        self.retries[job_id] = 0
        self.retry_delays[job_id] = []

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    delay = backoff_delays[attempt]
                    self.retry_counts[job_id] += 1
                    self.retries[job_id] = self.retry_counts[job_id]
                    self.retry_delays[job_id].append(delay)
                    self.delays.append(delay)
                    self.backoff_delays.append(delay)
                else:
                    return False
        return False