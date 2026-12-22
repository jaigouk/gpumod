from typing import Callable, Dict, Any, List

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.retry_delays: Dict[str, List[int]] = {}
        self.delays: Dict[str, List[int]] = {}
        self.backoff_delays: Dict[str, List[int]] = {}
        self.retry_history: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data):
        self.jobs[job_id] = data
        if job_id not in self.retry_counts:
            self.retry_counts[job_id] = 0
        if job_id not in self.retry_delays:
            self.retry_delays[job_id] = []
        if job_id not in self.delays:
            self.delays[job_id] = []
        if job_id not in self.backoff_delays:
            self.backoff_delays[job_id] = []
        if job_id not in self.retry_history:
            self.retry_history[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False
        data = self.jobs[job_id]
        self.retry_counts[job_id] = 0
        self.retry_delays[job_id] = []
        self.delays[job_id] = []
        self.backoff_delays[job_id] = []
        self.retry_history[job_id] = []

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    delay = 2 ** attempt  # 1, 2, 4
                    self.retry_counts[job_id] += 1
                    self.retry_delays[job_id].append(delay)
                    self.delays[job_id].append(delay)
                    self.backoff_delays[job_id].append(delay)
                    self.retry_history[job_id].append(delay)
        return False