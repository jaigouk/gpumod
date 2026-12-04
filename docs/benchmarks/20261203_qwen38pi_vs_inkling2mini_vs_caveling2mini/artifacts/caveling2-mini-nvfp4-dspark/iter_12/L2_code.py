from typing import Callable


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.retry_counts = {}
        self.recorded_delays = {}

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        self.retry_counts.setdefault(job_id, 0)
        self.recorded_delays.setdefault(job_id, [])

        delays = [1, 2, 4]

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    self.recorded_delays[job_id].append(delays[attempt])
                    self.retry_counts[job_id] = attempt + 1

        return False