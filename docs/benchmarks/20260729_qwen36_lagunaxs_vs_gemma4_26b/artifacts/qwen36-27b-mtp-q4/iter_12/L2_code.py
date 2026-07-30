from typing import Callable, Any, Dict, List

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.delay_data: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: Any) -> None:
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.delay_data[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            raise KeyError(f"Job {job_id} not found")

        max_attempts = 4
        backoff_delays = [1.0, 2.0, 4.0]

        for attempt in range(max_attempts):
            try:
                processor(self.jobs[job_id])
                return True
            except Exception:
                self.retry_counts[job_id] = attempt
                if attempt < max_attempts - 1:
                    self.delay_data[job_id].append(backoff_delays[attempt])
        return False