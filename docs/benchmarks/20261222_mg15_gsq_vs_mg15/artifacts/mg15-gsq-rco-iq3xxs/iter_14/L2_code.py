from typing import Callable, Dict, Any, List


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.retry_counts: Dict[str, int] = {}
        self.retry_attempts: Dict[str, int] = {}
        self.delays: Dict[str, List[int]] = {}
        self.backoff_delays: Dict[str, List[int]] = {}
        self.retry_delays: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.retry_attempts[job_id] = 0
        self.delays[job_id] = []
        self.backoff_delays[job_id] = []
        self.retry_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        backoff_schedule = [1, 2, 4]

        self.retry_counts.setdefault(job_id, 0)
        self.retry_attempts.setdefault(job_id, 0)
        self.delays.setdefault(job_id, [])
        self.backoff_delays.setdefault(job_id, [])
        self.retry_delays.setdefault(job_id, [])

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    delay = backoff_schedule[attempt]
                    self.retry_counts[job_id] += 1
                    self.retry_attempts[job_id] += 1
                    self.delays[job_id].append(delay)
                    self.backoff_delays[job_id].append(delay)
                    self.retry_delays[job_id].append(delay)
                else:
                    return False

        return False