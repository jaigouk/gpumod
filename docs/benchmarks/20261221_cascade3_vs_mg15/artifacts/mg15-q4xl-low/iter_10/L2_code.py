from typing import Callable


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.retry_counts = {}
        self.delays = []
        self.retry_delays = {}
        self.backoff_delays = []
        self.attempts = {}

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.retry_delays.setdefault(job_id, [])
        self.attempts.setdefault(job_id, 0)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        delays = [1, 2, 4]

        for attempt in range(4):
            self.attempts[job_id] = attempt + 1
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    delay = delays[attempt]
                    self.retry_counts[job_id] += 1
                    self.delays.append(delay)
                    self.retry_delays[job_id].append(delay)
                    self.backoff_delays.append(delay)

        return False