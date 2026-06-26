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
        while True:
            attempts += 1
            try:
                fn(data)
                return (True, attempts)
            except Exception:
                if attempts >= self.max_attempts:
                    return (False, attempts)


class JobQueue:
    def __init__(self):
        self._jobs: list[Job] = []
        self._policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs.append(job)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = None
        for j in self._jobs:
            if j.id == job_id:
                job = j
                break
        if job is None:
            return False
        success, _ = self._policy.run(processor, job.data)
        if success:
            self._jobs.remove(job)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        best_idx = 0
        for i in range(1, len(self._jobs)):
            if self._jobs[i].priority > self._jobs[best_idx].priority:
                best_idx = i
        return (self._jobs[best_idx].id, self._jobs[best_idx].data)