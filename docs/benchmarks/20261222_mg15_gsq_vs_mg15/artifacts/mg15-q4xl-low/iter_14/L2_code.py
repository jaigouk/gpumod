from typing import Callable, Any


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.retry_counts = {}
        self.delays = []
        self.backoff_delays = []
        self.retry_delays = []
        self.delay_history = {}
        self.backoff_history = {}

    def add_job(self, job_id: str, data: Any) -> None:
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.delay_history.setdefault(job_id, [])
        self.backoff_history.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        delays = [1, 2, 4]

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    self.retry_counts[job_id] = self.retry_counts.get(job_id, 0) + 1
                    delay = delays[attempt]
                    self.delays.append(delay)
                    self.backoff_delays.append(delay)
                    self.retry_delays.append(delay)
                    self.delay_history.setdefault(job_id, []).append(delay)
                    self.backoff_history.setdefault(job_id, []).append(delay)
                else:
                    self.retry_counts[job_id] = self.retry_counts.get(job_id, 0) + 1

        return False