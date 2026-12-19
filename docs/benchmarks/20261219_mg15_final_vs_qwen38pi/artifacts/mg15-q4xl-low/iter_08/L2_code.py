from typing import Callable, Dict, Any


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.retry_counts: Dict[str, int] = {}
        self.delays: Dict[str, list] = {}
        self.backoff_delays: list = []

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        if job_id not in self.retry_counts:
            self.retry_counts[job_id] = 0
        if job_id not in self.delays:
            self.delays[job_id] = []

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    delay = 2 ** attempt
                    self.delays[job_id].append(delay)
                    self.backoff_delays.append(delay)
                    self.retry_counts[job_id] += 1
        return False

    def get_retry_count(self, job_id: str) -> int:
        return self.retry_counts.get(job_id, 0)

    def get_delays(self, job_id: str) -> list:
        return list(self.delays.get(job_id, []))