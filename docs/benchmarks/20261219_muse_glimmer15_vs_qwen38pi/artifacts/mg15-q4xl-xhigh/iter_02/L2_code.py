from typing import Callable, Dict, List


class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, dict] = {}
        self.retry_counts: Dict[str, int] = {}
        self.retry_delays: Dict[str, List[int]] = {}
        self.attempt_counts: Dict[str, int] = {}
        self.job_retry_counts = self.retry_counts
        self.delays = self.retry_delays
        self.backoff_delays = self.retry_delays
        self.job_delays = self.retry_delays

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.retry_delays[job_id] = []
        self.attempt_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        retry_count = 0
        delays: List[int] = []
        self.retry_counts[job_id] = retry_count
        self.retry_delays[job_id] = delays
        self.attempt_counts[job_id] = 0

        for attempt in range(4):
            try:
                processor(data)
                self.attempt_counts[job_id] = attempt + 1
                self.retry_counts[job_id] = retry_count
                self.retry_delays[job_id] = delays
                return True
            except Exception:
                if attempt == 3:
                    self.attempt_counts[job_id] = attempt + 1
                    self.retry_counts[job_id] = retry_count
                    self.retry_delays[job_id] = delays
                    return False
                delay = 2 ** attempt
                delays.append(delay)
                retry_count += 1
                self.attempt_counts[job_id] = attempt + 1
                self.retry_counts[job_id] = retry_count
                self.retry_delays[job_id] = delays

        return False

    def get_retry_count(self, job_id: str) -> int:
        return self.retry_counts.get(job_id, 0)

    def get_retry_delays(self, job_id: str) -> List[int]:
        return list(self.retry_delays.get(job_id, []))