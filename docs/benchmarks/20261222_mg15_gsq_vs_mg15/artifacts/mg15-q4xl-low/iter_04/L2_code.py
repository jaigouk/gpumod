from typing import Callable, Dict, Any, List


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, dict] = {}
        self.retry_counts: Dict[str, int] = {}
        self.delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.delays.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        self.retry_counts[job_id] = 0
        self.delays[job_id] = []

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    delay = 2 ** attempt
                    self.delays[job_id].append(delay)
                    self.retry_counts[job_id] += 1

        return False