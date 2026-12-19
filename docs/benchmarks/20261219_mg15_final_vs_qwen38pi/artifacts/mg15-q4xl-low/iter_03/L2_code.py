from typing import Callable, Dict, Any, List


class JobQueue:
    def __init__(self) -> None:
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.attempt_counts: Dict[str, int] = {}
        self.backoff_delays: Dict[str, List[float]] = {}
        self.retry_delays: Dict[str, List[float]] = {}
        self.delays: Dict[str, List[float]] = {}
        self.job_delays: Dict[str, List[float]] = {}

    def add_job(self, job_id: str, data: Any) -> None:
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.attempt_counts[job_id] = 0
        self.backoff_delays[job_id] = []
        self.retry_delays[job_id] = []
        self.delays[job_id] = []
        self.job_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        max_attempts = 4
        delay_schedule = [1, 2, 4]

        self.retry_counts[job_id] = 0
        self.attempt_counts[job_id] = 0
        self.backoff_delays[job_id] = []
        self.retry_delays[job_id] = []
        self.delays[job_id] = []
        self.job_delays[job_id] = []

        for attempt in range(max_attempts):
            self.attempt_counts[job_id] = attempt + 1
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    self.retry_counts[job_id] += 1
                    delay = delay_schedule[attempt]
                    self.backoff_delays[job_id].append(delay)
                    self.retry_delays[job_id].append(delay)
                    self.delays[job_id].append(delay)
                    self.job_delays[job_id].append(delay)

        return False