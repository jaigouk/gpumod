from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple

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
        for _ in range(self.max_attempts):
            attempts += 1
            try:
                fn(data)
                return (True, attempts)
            except Exception:
                if attempts == self.max_attempts:
                    return (False, attempts)
                # backoff without actual sleep
                _ = 1 << attempts  # simulate exponential backoff factor
        return (False, 0)


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Job] = {}
        self._policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority, retries=0)
        self._jobs[job_id] = job

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, _ = self._policy.run(processor, job.data)
        if not success:
            job.retries += 1
        return success

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self._jobs:
            return None
        job_id, job = max(
            self._jobs.items(),
            key=lambda x: x[1].priority
        )
        return (job_id, job.data)