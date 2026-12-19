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

    def run(self, fn: Callable, data: dict) -> Tuple[bool, int]:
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
        self.jobs: list[Job] = []
        self.retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self.jobs.append(job)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        target_job = None
        for job in self.jobs:
            if job.id == job_id:
                target_job = job
                break

        if target_job is None:
            return False

        success, _ = self.retry_policy.run(processor, target_job.data)
        return success

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self.jobs:
            return None

        max_priority = max(job.priority for job in self.jobs)

        for i, job in enumerate(self.jobs):
            if job.priority == max_priority:
                # Extract data and remove from queue to maintain FIFO/Next logic
                result = (job.id, job.data)
                self.jobs.pop(i)
                return result
        return None