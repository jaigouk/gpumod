from typing import Callable, Dict, Any


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, dict] = {}
        self.retry_counts: Dict[str, int] = {}
        self.retry_delays: list = []
        self.delays: list = []
        self.backoff_delays: list = []
        self.job_delays: Dict[str, list] = {}
        self.job_retry_counts: Dict[str, int] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.job_retry_counts.setdefault(job_id, 0)
        self.job_delays.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        max_attempts = 4

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt == max_attempts - 1:
                    return False

                delay = 2 ** attempt  # 1, 2, 4
                self.retry_counts[job_id] = self.retry_counts.get(job_id, 0) + 1
                self.job_retry_counts[job_id] = self.job_retry_counts.get(job_id, 0) + 1
                self.retry_delays.append(delay)
                self.delays.append(delay)
                self.backoff_delays.append(delay)
                self.job_delays.setdefault(job_id, []).append(delay)

        return False