from typing import Callable, Any, Dict, List

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.backoff_history: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: Any):
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.backoff_history[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                # Increment the count of attempts made
                self.retry_counts[job_id] = attempt + 1

                # If we haven't reached the 4th attempt, record the backoff delay
                if attempt < 3:
                    delay = 2**attempt  # 1s, 2s, 4s
                    self.backoff_history[job_id].append(delay)

        return False