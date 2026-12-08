from typing import Callable


class JobQueue:
    def __init__(self) -> None:
        self.jobs = {}
        self.retry_counts = {}
        self.retry_delays = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.retry_delays.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        retry_count = 0
        delays = []

        for attempt in range(4):
            try:
                processor(data)
                self.retry_counts[job_id] = retry_count
                self.retry_delays[job_id] = delays
                return True
            except Exception:
                if attempt < 3:
                    delays.append(2 ** attempt)
                    retry_count += 1

        self.retry_counts[job_id] = retry_count
        self.retry_delays[job_id] = delays
        return False