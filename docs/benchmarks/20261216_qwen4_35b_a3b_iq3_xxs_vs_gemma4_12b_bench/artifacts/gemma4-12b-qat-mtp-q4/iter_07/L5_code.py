from dataclasses import dataclass
from typing import Callable, Any, List, Tuple, Optional

@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0

class RetryPolicy:
    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data: Any) -> Tuple[bool, int]:
        attempts_made = 0
        while attempts_made < self.max_attempts:
            try:
                fn(data)
                return True, attempts_made + 1
            except Exception:
                attempts_made += 1
        return False, attempts_made

class JobQueue:
    def __init__(self):
        self.jobs: List[Job] = []
        self.retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        new_job = Job(id=job_id, data=data, priority=priority)
        self.jobs.append(new_job)

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self.jobs:
            return None

        best_idx = -1
        max_priority = float('-inf')

        # Iterate to find the highest priority. 
        # By using strictly greater than, we preserve the first occurrence (FIFO).
        for i, job in enumerate(self.jobs):
            if job.priority > max_priority:
                max_priority = job.priority
                best_idx = i

        job = self.jobs.pop(best_idx)
        return (job.id, job.data)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        # Find the job by ID in the current queue
        job = next((j for j in self.jobs if j.id == job_id), None)

        if not job:
            return False

        success, _ = self.retry_policy.run(processor, job.data)

        if success:
            self.jobs.remove(job)

        return success