from typing import Callable, Dict, Any, List

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.delays: List[int] = []

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        delays = (1, 2, 4)
        self.retry_counts[job_id] = 0
        attempts = 0

        while attempts < 4:
            attempts += 1
            try:
                processor(data)
                self.retry_counts[job_id] = 0
                return True
            except Exception:
                if attempts < 4:
                    self.retry_counts[job_id] = attempts
                    self.delays.append(delays[attempts - 1])

        self.retry_counts[job_id] = 3
        return False