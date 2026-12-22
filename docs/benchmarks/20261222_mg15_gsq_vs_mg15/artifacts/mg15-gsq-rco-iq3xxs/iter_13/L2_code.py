from typing import Callable, Any

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.retry_counts = {}
        self.retry_delays = {}
        self.delays = {}
        self.backoff_delays = {}
        self.attempts = {}

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.retry_delays[job_id] = []
        self.delays[job_id] = []
        self.backoff_delays[job_id] = []
        self.attempts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs.get(job_id)
        if job_id not in self.retry_counts:
            self.retry_counts[job_id] = 0
            self.retry_delays[job_id] = []
            self.delays[job_id] = []
            self.backoff_delays[job_id] = []
        if job_id not in self.attempts:
            self.attempts[job_id] = 0

        delays = [1, 2, 4]

        for attempt_index in range(4):
            self.attempts[job_id] = attempt_index + 1
            try:
                processor(data)
                return True
            except Exception:
                if attempt_index < 3:
                    delay = delays[attempt_index]
                    self.retry_counts[job_id] += 1
                    self.retry_delays[job_id].append(delay)
                    self.delays[job_id].append(delay)
                    self.backoff_delays[job_id].append(delay)
        return False