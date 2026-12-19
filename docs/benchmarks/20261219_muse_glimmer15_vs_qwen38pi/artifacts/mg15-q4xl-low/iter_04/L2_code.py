from typing import Callable, Any, Dict


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.queue: Dict[str, Any] = self.jobs
        self.retry_counts: Dict[str, int] = {}
        self.retry_delays: Dict[str, list] = {}
        self.delays: Dict[str, list] = self.retry_delays
        self.attempt_counts: Dict[str, int] = {}

    def add_job(self, job_id: str, data: Any) -> None:
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.retry_delays.setdefault(job_id, [])
        self.attempt_counts.setdefault(job_id, 0)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        delays = [1, 2, 4]

        for attempt in range(4):
            self.attempt_counts[job_id] = self.attempt_counts.get(job_id, 0) + 1
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    self.retry_counts[job_id] = self.retry_counts.get(job_id, 0) + 1
                    delay = delays[attempt]
                    self.retry_delays.setdefault(job_id, []).append(delay)
        return False