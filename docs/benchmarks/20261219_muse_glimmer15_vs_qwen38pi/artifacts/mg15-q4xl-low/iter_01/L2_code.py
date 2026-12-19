from typing import Callable, Dict, Any


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.delays: Dict[str, list] = {}
        self.backoff_delays: Dict[str, list] = {}
        self.job_delays: Dict[str, list] = {}
        self.retry_history: Dict[str, list] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        if job_id not in self.retry_counts:
            self.retry_counts[job_id] = 0
        if job_id not in self.delays:
            self.delays[job_id] = []
        if job_id not in self.backoff_delays:
            self.backoff_delays[job_id] = []
        if job_id not in self.job_delays:
            self.job_delays[job_id] = []
        if job_id not in self.retry_history:
            self.retry_history[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False
        data = self.jobs[job_id]
        max_attempts = 4
        self.retry_counts[job_id] = 0
        self.delays[job_id] = []
        self.backoff_delays[job_id] = []
        self.job_delays[job_id] = []
        self.retry_history[job_id] = []
        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    delay = 2 ** attempt
                    self.retry_counts[job_id] += 1
                    self.delays[job_id].append(delay)
                    self.backoff_delays[job_id].append(delay)
                    self.job_delays[job_id].append(delay)
                    self.retry_history[job_id].append(delay)
        return False