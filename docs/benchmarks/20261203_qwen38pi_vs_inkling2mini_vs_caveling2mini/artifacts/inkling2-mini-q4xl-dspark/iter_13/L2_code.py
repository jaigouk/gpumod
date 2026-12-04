from typing import Callable, Dict, List


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, dict] = {}
        self.retry_counts: Dict[str, int] = {}
        self.delays: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        backoff = [1, 2, 4]  # exponential backoff for retries 1, 2, 3
        retries = 0
        recorded_delays: List[int] = []

        for attempt in range(4):
            try:
                processor(data)
                self.retry_counts[job_id] = retries
                self.delays[job_id] = list(recorded_delays)
                return True
            except Exception:
                if attempt < 3:
                    recorded_delays.append(backoff[attempt])
                    retries += 1

        self.retry_counts[job_id] = retries
        self.delays[job_id] = list(recorded_delays)
        return False