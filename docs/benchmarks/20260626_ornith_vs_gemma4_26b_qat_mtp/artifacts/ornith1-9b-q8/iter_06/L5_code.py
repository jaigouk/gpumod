from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple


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
                return (True, attempts)
            except Exception:
                if attempts < self.max_attempts:
                    pass  # backoff would go here; no actual sleep
                else:
                    return (False, attempts)
        return (False, self.max_attempts)


class JobQueue:
    def __init__(self):
        self._jobs: list[Job] = []
        self._policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs.append(job)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for job in self._jobs:
            if job.id == job_id:
                success, _ = self._policy.run(processor, job.data)
                return success
        return False

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self._jobs:
            return None
        sorted_jobs = sorted(
            self._jobs, key=lambda j: (j.priority, self._jobs.index(j))
        )
        job = sorted_jobs[0]
        return (job.id, job.data)