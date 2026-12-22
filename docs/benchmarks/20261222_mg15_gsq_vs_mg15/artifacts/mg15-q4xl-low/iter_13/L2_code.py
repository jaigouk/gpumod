from typing import Callable, Dict, Any


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.retry_delays: Dict[str, list] = {}
        self.delays: Dict[str, list] = {}
        self.backoff_delays: Dict[str, list] = {}
        self.history: Dict[str, list] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.retry_delays[job_id] = []
        self.delays[job_id] = []
        self.backoff_delays[job_id] = []
        self.history[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        if job_id not in self.retry_counts:
            self.retry_counts[job_id] = 0
        if job_id not in self.retry_delays:
            self.retry_delays[job_id] = []
            self.delays[job_id] = []
            self.backoff_delays[job_id] = []
            self.history[job_id] = []

        backoffs = [1, 2, 4]

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    delay = backoffs[attempt]
                    self.retry_counts[job_id] += 1
                    self.retry_delays[job_id].append(delay)
                    self.delays[job_id].append(delay)
                    self.backoff_delays[job_id].append(delay)
                    self.history[job_id].append(delay)
                else:
                    return False