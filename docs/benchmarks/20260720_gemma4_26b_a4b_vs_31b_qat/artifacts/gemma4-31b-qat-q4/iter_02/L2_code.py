from typing import Callable, Dict, Any, List

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.recorded_delays: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: Any):
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.recorded_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]

        while self.retry_counts[job_id] < 4:
            try:
                processor(data)
                return True
            except Exception:
                self.retry_counts[job_id] += 1

                # Record delay for retries 1, 2, and 3 (initial is attempt 0)
                if self.retry_counts[job_id] < 4:
                    delay = 2 ** (self.retry_counts[job_id] - 1)
                    self.recorded_delays[job_id].append(delay)

        return False