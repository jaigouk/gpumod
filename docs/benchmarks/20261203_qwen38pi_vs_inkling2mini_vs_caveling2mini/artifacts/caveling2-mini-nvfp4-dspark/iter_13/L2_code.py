from typing import Callable, Dict, Any, List

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.retry_counts: Dict[str, int] = {}
        self.recorded_delays: List[int] = []

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        backoff = [1, 2, 4]
        retries = 0
        for attempt in range(4):
            try:
                processor(data)
                self.retry_counts[job_id] = retries
                return True
            except Exception:
                if attempt < 3:
                    delay = backoff[attempt]
                    self.recorded_delays.append(delay)
                    retries += 1
        self.retry_counts[job_id] = retries
        return False