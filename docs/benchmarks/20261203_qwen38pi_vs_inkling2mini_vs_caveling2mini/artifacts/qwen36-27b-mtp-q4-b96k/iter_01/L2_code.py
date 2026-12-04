from typing import Callable, Any, Dict, List

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.delays: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: Any) -> None:
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        self.retry_counts[job_id] = 0
        self.delays[job_id] = []
        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                self.retry_counts[job_id] = attempt
                if attempt < 3:
                    self.delays[job_id].append(2 ** attempt)
        return False