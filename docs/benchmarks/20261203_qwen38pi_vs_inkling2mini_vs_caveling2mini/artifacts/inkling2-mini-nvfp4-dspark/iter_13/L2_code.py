from typing import Callable, Dict, List


class JobQueue:
    MAX_ATTEMPTS = 4
    BACKOFF_DELAYS = (1, 2, 4)

    def __init__(self) -> None:
        self.jobs: Dict[str, dict] = {}
        self.retry_counts: Dict[str, int] = {}
        self.retry_delays: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.retry_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]

        for attempt in range(self.MAX_ATTEMPTS):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < self.MAX_ATTEMPTS - 1:
                    delay = self.BACKOFF_DELAYS[attempt]
                    self.retry_counts[job_id] = self.retry_counts.get(job_id, 0) + 1
                    self.retry_delays.setdefault(job_id, []).append(delay)

        return False