from dataclasses import dataclass
from typing import Callable

@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0

class RetryPolicy:
    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        attempts = 0
        for _ in range(self.max_attempts):
            attempts += 1
            try:
                fn(data)
                return (True, attempts)
            except Exception:
                continue
        return (False, attempts)

class JobQueue:
    def __init__(self):
        self._jobs: dict[str, Job] = {}
        self._policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        job = max(self._jobs.values(), key=lambda j: j.priority)
        del self._jobs[job.id]
        return (job.id, job.data)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, _ = self._policy.run(processor, job.data)
        if success:
            del self._jobs[job_id]
        return success