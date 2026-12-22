from typing import Callable, Dict, Any


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.data: Dict[str, Dict[str, Any]] = self.jobs
        self.queue: Dict[str, Dict[str, Any]] = self.jobs
        self.retry_counts: Dict[str, int] = {}
        self.delays: Dict[str, list] = {}
        self.backoff_delays: Dict[str, list] = self.delays
        self.retry_delays: Dict[str, list] = self.delays
        self.delay_history: Dict[str, list] = self.delays
        self.recorded_delays: Dict[str, list] = self.delays
        self.attempts: Dict[str, int] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.retry_counts.setdefault(job_id, 0)
        self.delays.setdefault(job_id, [])
        self.attempts.setdefault(job_id, 0)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        self.delays.setdefault(job_id, [])
        self.retry_counts.setdefault(job_id, 0)
        self.attempts.setdefault(job_id, 0)

        for attempt in range(4):
            self.attempts[job_id] += 1
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    delay = 2 ** attempt
                    self.delays[job_id].append(delay)
                    self.retry_counts[job_id] += 1
                else:
                    return False
        return False