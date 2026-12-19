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
                if attempt == self.max_attempts:
                    return (False, attempt)
        return (False, self.max_attempts)


class JobQueue:
    def __init__(self, retry_policy: RetryPolicy | None = None):
        self._jobs: list[Job] = []
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = None
        for candidate in self._jobs:
            if candidate.id == job_id:
                job = candidate
                break
        if job is None:
            return False
        success, attempts_made = self.retry_policy.run(processor, job.data)
        job.retries = attempts_made
        if success:
            self._jobs.remove(job)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        best_index = 0
        for index in range(1, len(self._jobs)):
            if self._jobs[index].priority > self._jobs[best_index].priority:
                best_index = index
        job = self._jobs.pop(best_index)
        return (job.id, job.data)