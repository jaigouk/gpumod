from typing import Callable, Dict, List, Any

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.delay_records: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.delay_records[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        self.retry_counts.setdefault(job_id, 0)
        self.delay_records.setdefault(job_id, [])

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    delay = 2 ** attempt
                    self.delay_records[job_id].append(delay)
                    self.retry_counts[job_id] += 1
        return False