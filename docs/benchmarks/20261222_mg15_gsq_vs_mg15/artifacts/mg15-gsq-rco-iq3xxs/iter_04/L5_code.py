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
    def __init__(self, retry_policy: RetryPolicy | None = None):
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if job_id in self._jobs:
            self._jobs[job_id].data = data
            self._jobs[job_id].priority = priority
            return
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
        self._order.append(job_id)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries += attempts
        if success:
            del self._jobs[job_id]
            self._order.remove(job_id)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        selected_id = None
        selected_priority = None
        for job_id in self._order:
            job = self._jobs.get(job_id)
            if job is None:
                continue
            if selected_priority is None or job.priority > selected_priority:
                selected_id = job_id
                selected_priority = job.priority
        if selected_id is None:
            return None
        job = self._jobs.pop(selected_id)
        self._order.remove(selected_id)
        return (job.id, job.data)