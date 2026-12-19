from typing import Callable, Dict, List

class JobQueue:
    def __init__(self) -> None:
        self.jobs: Dict[str, dict] = {}
        self.retry_counts: Dict[str, int] = {}
        self.retry_delays: Dict[str, List[int]] = {}
        self.delays: Dict[str, List[int]] = self.retry_delays
        self.backoff_delays: Dict[str, List[int]] = self.retry_delays
        self.recorded_delays: Dict[str, List[int]] = self.retry_delays
        self.attempt_counts: Dict[str, int] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.retry_delays.setdefault(job_id, [])
        self.attempt_counts.setdefault(job_id, 0)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False
        data = self.jobs[job_id]
        self.retry_counts[job_id] = 0
        self.retry_delays[job_id] = []
        self.attempt_counts[job_id] = 0
        for attempt in range(4):
            self.attempt_counts[job_id] = attempt + 1
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    self.retry_delays[job_id].append(2 ** attempt)
                    self.retry_counts[job_id] += 1
        return False

    def get_retry_count(self, job_id: str) -> int:
        return self.retry_counts.get(job_id, 0)

    def get_retry_delays(self, job_id: str) -> List[int]:
        return list(self.retry_delays.get(job_id, []))

    def get_delays(self, job_id: str) -> List[int]:
        return list(self.retry_delays.get(job_id, []))