import dataclasses
from typing import Callable

@dataclasses.dataclass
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
                continue
        return False, attempts


class JobQueue:
    def __init__(self):
        self._jobs: list[Job] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        policy = RetryPolicy()
        job = next((j for j in self._jobs if j.id == job_id), None)
        if job is None:
            return False
        success, _ = policy.run(processor, job.data)
        if success:
            job.retries = 0
        else:
            job.retries += 1
        if success:
            self._jobs.remove(job)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        self._jobs.sort(key=lambda j: -j.priority)
        return self._jobs[0].id, self._jobs[0].data