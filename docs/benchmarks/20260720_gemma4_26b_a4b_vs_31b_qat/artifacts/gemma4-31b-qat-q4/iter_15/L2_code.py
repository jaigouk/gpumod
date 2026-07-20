from typing import Callable, Dict, Any, List

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_history: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: Any):
        self.jobs[job_id] = data
        self.retry_history[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs.get(job_id)
        if data is None:
            return False

        backoff_schedule = [1, 2, 4]
        attempts = 0
        max_attempts = 4

        while attempts < max_attempts:
            try:
                processor(data)
                return True
            except Exception:
                attempts += 1
                if attempts < max_attempts:
                    delay = backoff_schedule[attempts - 1]
                    self.retry_history[job_id].append(delay)
                else:
                    return False

        return False