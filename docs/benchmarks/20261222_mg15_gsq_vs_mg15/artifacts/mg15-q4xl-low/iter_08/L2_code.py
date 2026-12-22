from typing import Callable, Dict, Any


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.delays: list = []
        self.retry_delays: list = []
        self.job_delays: Dict[str, list] = {}

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.job_delays.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        delays = [1, 2, 4]

        self.retry_counts[job_id] = 0

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt == 3:
                    return False
                delay = delays[attempt]
                self.retry_counts[job_id] += 1
                self.delays.append(delay)
                self.retry_delays.append(delay)
                self.job_delays.setdefault(job_id, []).append(delay)

        return False