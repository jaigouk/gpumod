from typing import Callable


class JobQueue:
    def __init__(self) -> None:
        self.jobs = {}
        self.retry_counts = {}
        self.backoff_delays = {}
        self.retry_delays = self.backoff_delays
        self.delays = self.backoff_delays
        self.attempt_counts = {}
        self.all_delays = []

    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.backoff_delays[job_id] = []
        self.attempt_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        data = self.jobs[job_id]
        self.retry_counts[job_id] = 0
        self.backoff_delays[job_id] = []
        self.attempt_counts[job_id] = 0

        for attempt in range(4):
            try:
                processor(data)
                self.attempt_counts[job_id] = attempt + 1
                return True
            except Exception:
                self.attempt_counts[job_id] = attempt + 1
                if attempt == 3:
                    return False
                delay = 2 ** attempt
                self.backoff_delays[job_id].append(delay)
                self.all_delays.append(delay)
                self.retry_counts[job_id] += 1

        return False

    def get_retry_count(self, job_id: str) -> int:
        return self.retry_counts.get(job_id, 0)

    def get_backoff_delays(self, job_id: str) -> list:
        return list(self.backoff_delays.get(job_id, []))

    def get_retry_delays(self, job_id: str) -> list:
        return self.get_backoff_delays(job_id)

    def get_delays(self, job_id: str) -> list:
        return self.get_backoff_delays(job_id)