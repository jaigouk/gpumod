from typing import Callable, Dict, Any, List

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.recorded_delays: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]):
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs.get(job_id)
        if data is None:
            return False

        if job_id not in self.retry_counts:
            self.retry_counts[job_id] = 0
        if job_id not in self.recorded_delays:
            self.recorded_delays[job_id] = []

        max_attempts = 4
        while self.retry_counts[job_id] < max_attempts:
            try:
                processor(data)
                return True
            except Exception:
                self.retry_counts[job_id] += 1

                if self.retry_counts[job_id] < max_attempts:
                    # Exponential backoff: 2^0=1s, 2^1=2s, 2^2=4s
                    delay = 2 ** (self.retry_counts[job_id] - 1)
                    self.recorded_delays[job_id].append(delay)

        return False