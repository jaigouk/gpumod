from typing import Callable, Any, Dict, List

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.backoff_logs: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: Any):
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.backoff_logs[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs.get(job_id)
        if data is None:
            return False

        max_attempts = 4
        attempts = 0

        while attempts < max_attempts:
            try:
                processor(data)
                return True
            except Exception:
                attempts += 1
                if attempts < max_attempts:
                    # Backoff sequence: 2^0=1, 2^1=2, 2^2=4
                    delay = 2 ** (attempts - 1)
                    self.backoff_logs[job_id].append(delay)
                    self.retry_counts[job_id] = attempts

        return False