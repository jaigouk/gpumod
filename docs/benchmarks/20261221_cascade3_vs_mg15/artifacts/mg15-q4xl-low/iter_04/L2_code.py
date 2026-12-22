from typing import Callable


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.retry_counts = {}
        self.backoff_delays = {}
        self.delays = []

    def add_job(self, job_id: str, data):
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.backoff_delays.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        self.retry_counts[job_id] = 0
        self.backoff_delays[job_id] = []

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt == 3:
                    return False
                delay = 2 ** attempt
                self.retry_counts[job_id] += 1
                self.backoff_delays[job_id].append(delay)
                self.delays.append(delay)
        return False