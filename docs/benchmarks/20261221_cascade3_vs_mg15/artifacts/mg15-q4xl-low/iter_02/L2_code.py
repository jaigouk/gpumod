from typing import Callable


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.retry_counts = {}
        self.delays = {}
        self.backoff_delays = {}
        self.retry_delays = {}
        self.attempts = {}

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            self.retry_counts[job_id] = 0
            self.delays[job_id] = []
            self.backoff_delays[job_id] = []
            self.retry_delays[job_id] = []
            self.attempts[job_id] = 0
            return False

        data = self.jobs[job_id]
        backoff = [1, 2, 4]
        delays = []

        self.delays[job_id] = delays
        self.backoff_delays[job_id] = delays
        self.retry_delays[job_id] = delays

        for attempt in range(4):
            try:
                processor(data)
                self.attempts[job_id] = attempt + 1
                self.retry_counts[job_id] = attempt
                return True
            except Exception:
                self.attempts[job_id] = attempt + 1
                if attempt < 3:
                    delays.append(backoff[attempt])

        self.retry_counts[job_id] = 3
        return False