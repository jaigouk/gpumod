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
        for attempt in range(1, self.max_attempts + 1):
            try:
                fn(data)
                return (True, attempt)
            except Exception:
                pass
        return (False, self.max_attempts)

class JobQueue:
    def __init__(self):
        self._jobs: list[Job] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        target = next((j for j in self._jobs if j.id == job_id), None)
        if target is None:
            return False
        policy = RetryPolicy()
        success, _ = policy.run(processor, target.data)
        if not success:
            target.retries += 1
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        highest = max(self._jobs, key=lambda j: j.priority)
        return (highest.id, highest.data)