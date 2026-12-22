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
                continue
        return (False, self.max_attempts)


class JobQueue:
    def __init__(self, retry_policy: RetryPolicy | None = None, max_attempts: int = 4):
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy(max_attempts=max_attempts)
        self._jobs: dict[str, Job] = {}
        self._queue: list[Job] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        self._queue.append(job)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts_made = self.retry_policy.run(processor, job.data)
        job.retries = attempts_made - 1 if attempts_made > 0 else 0
        if success:
            self._jobs.pop(job_id, None)
            self._queue = [queued for queued in self._queue if queued.id != job_id]
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._queue:
            return None
        next_job = max(self._queue, key=lambda job: job.priority)
        self._queue.remove(next_job)
        return (next_job.id, next_job.data)