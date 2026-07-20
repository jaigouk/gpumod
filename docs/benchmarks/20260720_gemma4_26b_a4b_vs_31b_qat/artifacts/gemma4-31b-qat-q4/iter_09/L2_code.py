from typing import Callable, Dict, Any, List

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.delay_records: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]):
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.delay_records[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs.get(job_id)
        if data is None:
            return False

        max_attempts = 4

        while self.retry_counts[job_id] < max_attempts:
            try:
                processor(data)
                return True
            except Exception:
                self.retry_counts[job_id] += 1

                # If we have attempts remaining, record the exponential backoff delay
                if self.retry_counts[job_id] < max_attempts:
                    # Attempt 1 failure -> Delay 1s (2^0)
                    # Attempt 2 failure -> Delay 2s (2^1)
                    # Attempt 3 failure -> Delay 4s (2^2)
                    delay = 2 ** (self.retry_counts[job_id] - 1)
                    self.delay_records[job_id].append(delay)

        return False