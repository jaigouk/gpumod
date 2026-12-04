from typing import Callable, Dict, List

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, dict] = {}
        self.retry_counts: Dict[str, int] = {}
        self.retry_delays: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        delays: List[int] = []
        retries = 0
        success = False

        for attempt in range(4):
            try:
                processor(data)
                success = True
                break
            except Exception:
                if attempt < 3:
                    delays.append(2 ** attempt)
                    retries += 1

        self.retry_counts[job_id] = self.retry_counts.get(job_id, 0) + retries
        self.retry_delays[job_id] = self.retry_delays.get(job_id, []) + delays
        return success