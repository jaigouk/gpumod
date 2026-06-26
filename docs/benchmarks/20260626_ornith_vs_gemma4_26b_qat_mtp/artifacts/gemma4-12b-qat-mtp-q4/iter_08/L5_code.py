from dataclasses import dataclass
from typing import Callable, Tuple, Optional

@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0

class RetryPolicy:
    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            try:
                fn(data)
                return True, attempts + 1
            except Exception:
                attempts += 1
        return False, attempts

class JobQueue:
    def __init__(self):
        self.jobs = []
        self.counter = 0
        self.retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        # Use -priority for descending order and counter for FIFO within same priority
        self.jobs.append((-priority, self.counter, job))
        self.jobs.sort()
        self.counter += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for _, _, job in self.jobs:
            if job.id == job_id:
                success, _ = self.retry_policy.run(processor, job.data)
                return success
        return False

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self.jobs:
            return None
        _, _, job = self.jobs.pop(0)
        return (job.id, job.data)