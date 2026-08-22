from typing import Callable

class JobQueue:
    def __init__(self) -> None:
        self.jobs = {}
        self.retry_counts = {}
        self.retry_delays = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.retry_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        self.retry_counts[job_id] = 0
        self.retry_delays[job_id] = []

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    delay = 2 ** attempt
                    self.retry_counts[job_id] = attempt + 1
                    self.retry_delays[job_id].append(delay)

        return False