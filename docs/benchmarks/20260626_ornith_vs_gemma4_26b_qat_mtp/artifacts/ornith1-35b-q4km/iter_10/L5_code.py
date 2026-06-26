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
                return True, attempts
            except Exception:
                pass
        return False, attempts


class JobQueue:
    def __init__(self):
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if job_id not in self._jobs:
            self._order.append(job_id)
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False
        policy = RetryPolicy()
        success, _ = policy.run(processor, self._jobs[job_id].data)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        best_id = None
        best_priority = None
        for job_id in self._order:
            job = self._jobs[job_id]
            if best_priority is None or job.priority > best_priority:
                best_priority = job.priority
                best_id = job_id
        if best_id is not None:
            job = self._jobs[best_id]
            return job.id, job.data
        return None