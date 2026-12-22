from typing import Callable, Any, Dict, List


class JobQueue:
    def __init__(self) -> None:
        self.jobs: Dict[str, Any] = {}
        self._jobs: Dict[str, Any] = self.jobs
        self.queue: Dict[str, Any] = self.jobs
        self.retry_counts: Dict[str, int] = {}
        self.retry_delay: Dict[str, List[float]] = {}
        self.retry_delays: Dict[str, List[float]] = self.retry_delay
        self.delays: Dict[str, List[float]] = self.retry_delay
        self.backoff_delays: Dict[str, List[float]] = self.retry_delay
        self.attempts: Dict[str, int] = {}
        self.job_delays: Dict[str, List[float]] = self.retry_delay

    def add_job(self, job_id: str, data: Any) -> None:
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.retry_delay.setdefault(job_id, [])

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        self.retry_counts.setdefault(job_id, 0)
        self.retry_delay.setdefault(job_id, [])
        self.attempts[job_id] = 0

        for attempt in range(4):
            self.attempts[job_id] = attempt + 1
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    delay = float(2 ** attempt)
                    self.retry_delay[job_id].append(delay)
                    self.retry_counts[job_id] += 1
        return False