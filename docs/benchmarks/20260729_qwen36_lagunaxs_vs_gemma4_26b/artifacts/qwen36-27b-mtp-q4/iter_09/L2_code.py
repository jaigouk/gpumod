from typing import Callable, Any

class JobQueue:
    def __init__(self):
        self.jobs: dict[str, Any] = {}
        self.retry_counts: dict[str, int] = {}
        self.delay_records: dict[str, list[float]] = {}

    def add_job(self, job_id: str, data: Any) -> None:
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0
        self.delay_records[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            raise KeyError(job_id)

        data = self.jobs[job_id]
        attempts = 0
        delays = [1, 2, 4]

        while attempts < 4:
            try:
                processor(data)
                self.retry_counts[job_id] = attempts
                return True
            except Exception:
                attempts += 1
                if attempts < 4:
                    self.delay_records[job_id].append(delays[attempts - 1])
                self.retry_counts[job_id] = attempts

        return False