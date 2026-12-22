from dataclasses import dataclass
from typing import Callable, Any, Optional, Dict


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[bool, int]:
        attempts = 0
        last_exception = None
        for attempts in range(1, self.max_attempts + 1):
            try:
                fn(*args, **kwargs)
                return True, attempts
            except Exception as e:
                last_exception = e
                if attempts < self.max_attempts:
                    # No actual sleep, just proceed to next attempt
                    continue
        return False, attempts


class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Job] = {}
        self._by_priority: Dict[int, list] = {}
        self._retry_policy = RetryPolicy(max_attempts=4)

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        if priority not in self._by_priority:
            self._by_priority[priority] = []
        self._by_priority[priority].append(job)
        # Maintain FIFO within same priority
        if priority in self._by_priority:
            self._by_priority[priority].sort(key=lambda j: int(j.id.split('-')[1]) if '-' in j.id else 0)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if not job:
            return False

        # Use RetryPolicy to handle retries
        success, attempts = self._retry_policy.run(processor, job.data)

        if success:
            job.retries = 0
        else:
            job.retries += 1

        return success

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        # Find highest priority (lowest number)
        max_priority = max(self._by_priority.keys()) if self._by_priority else None

        if max_priority is None or not self._by_priority.get(max_priority):
            return None

        # Get first job with highest priority (FIFO)
        priority_jobs = self._by_priority[max_priority]
        job = priority_jobs[0]

        # Remove from queue
        priority_jobs.pop(0)
        if not priority_jobs:
            del self._by_priority[max_priority]

        return (job.id, job.data)