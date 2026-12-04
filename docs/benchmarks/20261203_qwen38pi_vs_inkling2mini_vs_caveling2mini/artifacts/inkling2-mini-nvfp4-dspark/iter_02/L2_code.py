from collections.abc import Callable


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.retry_counts = {}
        self.recorded_delays = {}

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        delays = [1, 2, 4]  # exponential backoff: 1s, 2s, 4s
        self.retry_counts[job_id] = 0
        self.recorded_delays[job_id] = []

        for attempt in range(4):  # initial attempt + 3 retries
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    self.retry_counts[job_id] += 1
                    self.recorded_delays[job_id].append(delays[attempt])

        return False