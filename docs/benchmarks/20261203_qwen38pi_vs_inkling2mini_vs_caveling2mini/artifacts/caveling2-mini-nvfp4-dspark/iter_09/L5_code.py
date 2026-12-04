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
        for _ in range(max(0, self.max_attempts)):
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                continue
        return False, attempts


class JobQueue:
    def __init__(self, retry_policy: RetryPolicy | None = None):
        self._jobs: list[tuple[int, Job]] = []
        self._next_seq = 0
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs.append((self._next_seq, job))
        self._next_seq += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for i, (_, job) in enumerate(self._jobs):
            if job.id == job_id:
                success, attempts = self._retry_policy.run(processor, job.data)
                job.retries = max(0, attempts - 1)
                del self._jobs[i]
                return success
        return False

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        max_priority = max(job.priority for _, job in self._jobs)
        candidates = [(seq, job) for seq, job in self._jobs if job.priority == max_priority]
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1].id, candidates[0][1].data