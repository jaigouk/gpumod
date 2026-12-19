from typing import Callable, Dict, List


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, dict] = {}
        self.retry_counts: Dict[str, int] = {}
        self.retry_delays: Dict[str, List[int]] = {}
        self.backoff_delays: Dict[str, List[int]] = self.retry_delays
        self.delays: List[int] = []

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.retry_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False
        data = self.jobs[job_id]
        self.retry_counts[job_id] = 0
        self.retry_delays[job_id] = []
        self.delays = []
        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt == 3:
                    break
                delay = 2 ** attempt
                self.retry_counts[job_id] += 1
                self.retry_delays[job_id].append(delay)
                self.delays.append(delay)
        return False

    def get_retry_count(self, job_id: str) -> int:
        return self.retry_counts.get(job_id, 0)

    def get_retry_delays(self, job_id: str) -> List[int]:
        return list(self.retry_delays.get(job_id, []))