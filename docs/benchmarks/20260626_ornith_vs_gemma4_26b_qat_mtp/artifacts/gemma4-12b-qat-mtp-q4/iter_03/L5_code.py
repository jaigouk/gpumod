from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple, Optional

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
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                pass
        return False, attempts

class JobQueue:
    def __init__(self):
        self.jobs: List[Job] = []
        self.retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        new_job = Job(id=job_id, data=data, priority=priority)
        self.jobs.append(new_job)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = next((j for j in self.jobs if j.id == job_id), None)
        if job is None:
            return False

        success, _ = self.retry_policy.run(processor, job.data)
        if success:
            self.jobs.remove(job)
        return success

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self.jobs:
            return None

        max_priority = -float('inf')
        best_idx = -1

        for i, job in enumerate(self.jobs):
            if job.priority > max_priority:
                max_priority = job.priority
                best_idx = i

        if best_idx == -1:
            return None

        return (self.jobs[best_idx].id, self.jobs[best_idx].data)