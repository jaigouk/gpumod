from typing import Callable, Dict, Any


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.retry_counts: Dict[str, int] = {}
        self.delays: list[int] = []
        self.retry_delays: Dict[str, list[int]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.retry_delays.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs.get(job_id)
        max_attempts = 4
        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt == max_attempts - 1:
                    return False
                delay = 2 ** attempt
                self.retry_counts[job_id] = self.retry_counts.get(job_id, 0) + 1
                self.delays.append(delay)
                self.retry_delays.setdefault(job_id, []).append(delay)
        return False