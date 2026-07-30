from typing import Callable, Dict, List

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, dict] = {}
        self.retry_delays: Dict[str, List[float]] = {}
        self.retry_counts: Dict[str, int] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.retry_delays[job_id] = []
        self.retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    delay = 2 ** attempt
                    self.retry_delays[job_id].append(delay)
                    self.retry_counts[job_id] += 1
        return False