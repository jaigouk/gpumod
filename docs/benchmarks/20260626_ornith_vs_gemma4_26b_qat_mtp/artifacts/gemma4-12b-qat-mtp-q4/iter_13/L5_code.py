from dataclasses import dataclass
from typing import Callable, Tuple, Optional, Dict, List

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
        self.jobs: Dict[str, Job] = {}
        self.order: List[str] = []
        self.retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self.jobs[job_id] = job
        self.order.append(job_id)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self.jobs:
            return False

        job = self.jobs[job_id]
        success, _ = self.retry_policy.run(processor, job.data)

        # Remove job from queue after execution attempt
        del self.jobs[job_id]
        if job_id in self.order:
            self.order.remove(job_id)

        return success

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self.jobs:
            return None

        # Find the highest priority available
        max_priority = max(job.priority for job in self.jobs.values())

        # Return the first job (FIFO) that matches that priority
        for job_id in self.order:
            if job_id in self.jobs and self.jobs[job_id].priority == max_priority:
                job = self.jobs[job_id]
                return (job.id, job.data)

        return None