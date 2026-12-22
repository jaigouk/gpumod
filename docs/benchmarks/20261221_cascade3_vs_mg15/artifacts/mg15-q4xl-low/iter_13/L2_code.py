from typing import Callable


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.retry_counts = {}
        self.attempts = {}
        self.delays = {}
        self.backoff_delays = self.delays
        self.retry_delays = self.delays
        self.delay_history = self.delays
        self.backoff_history = self.delays

    def add_job(self, job_id: str, data):
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.attempts.setdefault(job_id, 0)
        self.delays.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        self.retry_counts.setdefault(job_id, 0)
        self.attempts.setdefault(job_id, 0)
        self.delays.setdefault(job_id, [])

        for attempt in range(4):
            self.attempts[job_id] = attempt + 1
            try:
                processor(data)
                return True
            except Exception:
                if attempt == 3:
                    return False
                delay = 2 ** attempt
                self.retry_counts[job_id] += 1
                self.delays[job_id].append(delay)

        return False