from typing import Callable, Dict, List


class JobQueue:
    def __init__(self) -> None:
        self.jobs: Dict[str, dict] = {}
        self.retry_counts: Dict[str, int] = {}
        self.retry_delays: Dict[str, List[int]] = {}
        self.delays: Dict[str, List[int]] = self.retry_delays
        self.backoff_delays: Dict[str, List[int]] = self.retry_delays

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.retry_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        delays: List[int] = []
        retry_count = 0

        for attempt in range(4):
            try:
                processor(data)
            except Exception:
                if attempt < 3:
                    delays.append(2 ** attempt)
                    retry_count += 1
                    self.retry_counts[job_id] = retry_count
                    self.retry_delays[job_id] = list(delays)
                else:
                    self.retry_counts[job_id] = retry_count
                    self.retry_delays[job_id] = list(delays)
            else:
                self.retry_counts[job_id] = retry_count
                self.retry_delays[job_id] = list(delays)
                return True

        return False