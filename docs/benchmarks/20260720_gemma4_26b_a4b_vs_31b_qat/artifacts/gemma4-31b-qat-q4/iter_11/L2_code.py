from typing import Callable, Any, Dict, List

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
        backoffs = [1, 2, 4]

        while self.retry_counts[job_id] < 4:
            try:
                processor(data)
                return True
            except Exception:
                attempt = self.retry_counts[job_id]
                if attempt < 3:
                    delay = backoffs[attempt]
                    self.recorded_delays[job_id].append(delay)

                self.retry_counts[job_id] += 1

        return False