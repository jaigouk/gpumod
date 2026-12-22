from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0
    _seq: int = field(default=0, repr=False, compare=False)


class RetryPolicy:
    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        for attempt in range(1, self.max_attempts + 1):
            try:
                fn(data)
                return True, attempt
            except Exception:
                continue
        return False, self.max_attempts


class JobQueue:
    def __init__(self):
        self._jobs: dict[str, Job] = {}
        self._seq = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._seq += 1
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority, _seq=self._seq)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        policy = RetryPolicy()
        success, attempts = policy.run(processor, job.data)
        job.retries = attempts
        if success:
            del self._jobs[job_id]
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        job = min(self._jobs.values(), key=lambda j: (-j.priority, j._seq))
        del self._jobs[job.id]
        return job.id, job.data