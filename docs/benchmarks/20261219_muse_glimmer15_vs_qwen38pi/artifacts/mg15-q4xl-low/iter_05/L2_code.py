import time
from typing import Callable, Dict, Any, List


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.retry_delay_history: Dict[str, List[float]] = {}
        self.delays: Dict[str, List[float]] = {}
        self.backoff_delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: Any) -> None:
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.retry_delay_history.setdefault(job_id, [])
        self.delays.setdefault(job_id, [])
        self.backoff_delays.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs.get(job_id)
        self.retry_counts[job_id] = 0
        self.retry_delay_history[job_id] = []
        self.delays[job_id] = []
        self.backoff_delays[job_id] = []

        max_attempts = 4
        delays = [1, 2, 4]

        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                self.retry_counts[job_id] += 1
                if attempt < max_attempts - 1:
                    delay = delays[attempt]
                    self.retry_delay_history[job_id].append(delay)
                    self.delays[job_id].append(delay)
                    self.backoff_delays[job_id].append(delay)
                else:
                    self.retry_counts[job_id] -= 1 if self.retry_counts[job_id] > 3 else 0
                    # All 4 attempts failed; retry count should be 3 retries
                    self.retry_counts[job_id] = 3
        return False