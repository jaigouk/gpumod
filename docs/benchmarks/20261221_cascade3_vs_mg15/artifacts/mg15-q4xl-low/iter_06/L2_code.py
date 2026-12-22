from typing import Callable, Any, Dict, List


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.retry_delays: Dict[str, List[int]] = {}
        self.delays: Dict[str, List[int]] = {}
        self.backoff_delays: Dict[str, List[int]] = {}
        self.attempts: Dict[str, int] = {}
        self.retry_history: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.retry_delays.setdefault(job_id, [])
        self.delays.setdefault(job_id, [])
        self.backoff_delays.setdefault(job_id, [])
        self.attempts.setdefault(job_id, 0)
        self.retry_history.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        max_attempts = 4
        delay = 1

        for attempt in range(max_attempts):
            self.attempts[job_id] = attempt + 1
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    self.retry_counts[job_id] = self.retry_counts.get(job_id, 0) + 1
                    self.retry_delays.setdefault(job_id, []).append(delay)
                    self.delays.setdefault(job_id, []).append(delay)
                    self.backoff_delays.setdefault(job_id, []).append(delay)
                    self.retry_history.setdefault(job_id, []).append(delay)
                    delay *= 2

        return False