from typing import Callable, Dict, Any, List


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, dict] = {}
        self.retry_counts: Dict[str, int] = {}
        self.delays: Dict[str, List[int]] = {}
        self.retry_delays: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.delays[job_id] = []
        self.retry_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        self.retry_counts.setdefault(job_id, 0)
        self.delays.setdefault(job_id, [])
        self.retry_delays.setdefault(job_id, [])

        backoff_delays = [1, 2, 4]

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    self.retry_counts[job_id] += 1
                    delay = backoff_delays[attempt]
                    self.delays[job_id].append(delay)
                    self.retry_delays[job_id].append(delay)

        return False