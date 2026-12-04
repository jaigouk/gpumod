from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data: Any) -> tuple[bool, int]:
        attempts = 0
        for _ in range(self.max_attempts):
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                continue
        return False, attempts


class JobQueue:
    def __init__(self):
        self._jobs: list[Job] = []
        self._policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for idx, job in enumerate(self._jobs):
            if job.id == job_id:
                success, attempts = self._policy.run(processor, job.data)
                job.retries = attempts
                if success:
                    del self._jobs[idx]
                return success
        return False

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        idx = min(range(len(self._jobs)), key=lambda i: (-self._jobs[i].priority, i))
        job = self._jobs[idx]
        return job.id, job.data