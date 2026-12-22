from typing import Callable, Dict, Any, List


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.queue: List[str] = []
        self.retry_counts: Dict[str, int] = {}
        self.retries: Dict[str, int] = self.retry_counts
        self.attempt_counts: Dict[str, int] = {}
        self.delays: List[float] = []
        self.retry_delays: List[float] = self.delays
        self.backoff_delays: List[float] = self.delays
        self.delay_history: List[float] = self.delays
        self.job_delays: Dict[str, List[float]] = {}
        self.delays_by_job: Dict[str, List[float]] = self.job_delays
        self.backoff_history: Dict[str, List[float]] = self.job_delays

    def add_job(self, job_id: str, data: Any) -> None:
        self.jobs[job_id] = data
        self.queue.append(job_id)
        self.retry_counts.setdefault(job_id, 0)
        self.attempt_counts.setdefault(job_id, 0)
        self.job_delays.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False
        data = self.jobs[job_id]
        max_attempts = 4
        self.retry_counts.setdefault(job_id, 0)
        self.attempt_counts.setdefault(job_id, 0)
        self.job_delays.setdefault(job_id, [])
        for attempt in range(max_attempts):
            self.attempt_counts[job_id] += 1
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    delay = 2 ** attempt
                    self.retry_counts[job_id] += 1
                    self.delays.append(delay)
                    self.job_delays[job_id].append(delay)
                else:
                    return False
        return False