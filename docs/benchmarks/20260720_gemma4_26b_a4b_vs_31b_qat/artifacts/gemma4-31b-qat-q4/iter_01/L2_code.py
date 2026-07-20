from typing import Callable, Any, Dict, List

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_logs: Dict[str, List[int]] = {}
        self.attempt_counts: Dict[str, int] = {}

    def add_job(self, job_id: str, data: Any):
        self.jobs[job_id] = data
        self.attempt_counts[job_id] = 0
        self.retry_logs[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs.get(job_id)
        if data is None:
            return False

        max_attempts = 4
        backoff_delays = [1, 2, 4]

        while self.attempt_counts[job_id] < max_attempts:
            try:
                processor(data)
                return True
            except Exception:
                current_attempt = self.attempt_counts[job_id] + 1
                self.attempt_counts[job_id] = current_attempt

                if current_attempt < max_attempts:
                    delay = backoff_delays[current_attempt - 1]
                    self.retry_logs[job_id].append(delay)

        return False