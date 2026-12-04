from typing import Callable, Any, Dict, List

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.delay_records: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: Any):
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.delay_records[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        backoff_delays = [1, 2, 4]
        retry_count = 0

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < len(backoff_delays):
                    self.delay_records[job_id].append(backoff_delays[attempt])
                retry_count += 1

        self.retry_counts[job_id] = retry_count
        return False