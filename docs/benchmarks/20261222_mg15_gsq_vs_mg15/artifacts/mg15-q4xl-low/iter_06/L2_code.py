from typing import Callable, Dict, Any, List


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.delays: Dict[str, List[float]] = {}
        self.backoff_delays: Dict[str, List[float]] = {}
        self.retry_delays: Dict[str, List[float]] = {}
        self.attempts: Dict[str, int] = {}

    def add_job(self, job_id: str, data: Any) -> None:
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.delays.setdefault(job_id, [])
        self.backoff_delays.setdefault(job_id, [])
        self.retry_delays.setdefault(job_id, [])
        self.attempts.setdefault(job_id, 0)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        max_attempts = 4

        for attempt in range(max_attempts):
            self.attempts[job_id] = attempt + 1
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    delay = 2 ** attempt
                    self.retry_counts[job_id] = self.retry_counts.get(job_id, 0) + 1
                    self.delays.setdefault(job_id, []).append(delay)
                    self.backoff_delays.setdefault(job_id, []).append(delay)
                    self.retry_delays.setdefault(job_id, []).append(delay)

        return False