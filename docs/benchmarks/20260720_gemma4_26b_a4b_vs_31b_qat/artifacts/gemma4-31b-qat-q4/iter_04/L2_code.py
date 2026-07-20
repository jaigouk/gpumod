from typing import Callable, Dict, Any, List

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.delay_logs: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]):
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.delay_logs[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs.get(job_id)
        if data is None:
            return False

        backoff_schedule = [1, 2, 4]

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                # Track total attempts (1 initial + retries)
                self.retry_counts[job_id] = attempt + 1

                # Record backoff delay if we are not yet at the final attempt
                if attempt < 3:
                    delay = backoff_schedule[attempt]
                    self.delay_logs[job_id].append(delay)

        return False