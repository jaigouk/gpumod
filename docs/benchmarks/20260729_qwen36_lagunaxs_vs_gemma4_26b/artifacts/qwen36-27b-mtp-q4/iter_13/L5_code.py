from dataclasses import dataclass
from typing import Callable, Any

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
        for attempt in range(1, self.max_attempts + 1):
            try:
                fn(data)
                return (True, attempt)
            except Exception:
                if attempt == self.max_attempts:
                    return (False, attempt)

class JobQueue:
    def __init__(self):
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        self._order.append(job_id)

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._order:
            return None
        best_id = self._order[0]
        best_priority = self._jobs[best_id].priority
        for job_id in self._order[1:]:
            job = self._jobs[job_id]
            if job.priority > best_priority:
                best_id = job_id
                best_priority = job.priority
        return (best_id, self._jobs[best_id].data)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False
        job = self._jobs[job_id]
        success, _ = self._retry_policy.run(processor, job.data)
        return success