from typing import Callable, Dict, Any


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.backoff_delays: Dict[str, list] = {}
        self.retry_delays: Dict[str, list] = {}
        self.delays: Dict[str, list] = {}
        self.attempts: Dict[str, int] = {}

    def add_job(self, job_id: str, data):
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.backoff_delays.setdefault(job_id, [])
        self.retry_delays.setdefault(job_id, [])
        self.delays.setdefault(job_id, [])
        self.attempts.setdefault(job_id, 0)
        return True

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            raise KeyError(job_id)
        data = self.jobs[job_id]
        delays = [1, 2, 4]
        self.retry_counts[job_id] = 0
        self.backoff_delays[job_id] = []
        self.retry_delays[job_id] = []
        self.delays[job_id] = []
        self.attempts[job_id] = 0

        for attempt in range(4):
            self.attempts[job_id] = attempt + 1
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    self.retry_counts[job_id] += 1
                    delay = delays[attempt]
                    self.backoff_delays[job_id].append(delay)
                    self.retry_delays[job_id].append(delay)
                    self.delays[job_id].append(delay)
                else:
                    self.retry_counts[job_id] = 3
        return False