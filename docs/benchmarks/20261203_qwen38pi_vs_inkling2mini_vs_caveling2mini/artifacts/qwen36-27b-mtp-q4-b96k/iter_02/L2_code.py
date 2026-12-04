from typing import Callable, Dict, Any, List

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.recorded_delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.recorded_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            raise KeyError(f"Job {job_id} not found")

        data = self.jobs[job_id]
        self.retry_counts[job_id] = 0
        self.recorded_delays[job_id] = []

        for attempt in range(4):
            self.retry_counts[job_id] = attempt + 1
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    self.recorded_delays[job_id].append(2 ** attempt)
        return False