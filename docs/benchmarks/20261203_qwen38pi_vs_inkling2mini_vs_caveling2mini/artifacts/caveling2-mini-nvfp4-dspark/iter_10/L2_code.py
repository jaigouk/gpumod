from typing import Callable


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.retry_counts = {}
        self.recorded_delays = []

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        retry_count = self.retry_counts.get(job_id, 0)
        self.retry_counts[job_id] = retry_count
        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    delay = 2 ** attempt  # 1s, 2s, 4s
                    self.recorded_delays.append(delay)
                    self.retry_counts[job_id] = self.retry_counts.get(job_id, 0) + 1
        return False