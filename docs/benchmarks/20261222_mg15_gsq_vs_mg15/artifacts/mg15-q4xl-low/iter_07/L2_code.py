from typing import Callable, Dict, Any, List


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.retry_delays: Dict[str, List[float]] = {}
        self.delays: Dict[str, List[float]] = self.retry_delays

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.retry_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        max_attempts = 4
        for attempt in range(max_attempts):
            try:
                processor(data)
                self.retry_counts[job_id] = attempt
                return True
            except Exception:
                self.retry_counts[job_id] = attempt + 1
                if attempt < max_attempts - 1:
                    self.retry_delays[job_id].append(float(2 ** attempt))
        return False