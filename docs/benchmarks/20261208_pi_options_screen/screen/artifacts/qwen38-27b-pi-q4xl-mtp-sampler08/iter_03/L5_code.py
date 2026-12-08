from dataclasses import dataclass, field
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
                return (True, attempts)
            except Exception:
                continue
        return (False, attempts)


class JobQueue:
    def __init__(self, retry_policy: RetryPolicy | None = None):
        self._jobs: dict[str, Job] = {}
        self._retry_policy = retry_policy or RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise ValueError(f"Job {job_id} not found")
        job = self._jobs[job_id]
        success, attempts_made = self._retry_policy.run(processor, job.data)
        job.retries = attempts_made
        if success:
            del self._jobs[job_id]
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Sort by priority descending, then by insertion order (FIFO)
        # Since dict preserves insertion order in Python 3.7+, we can
        # group by priority and pick the highest priority group, then
        # return the first job in that group (oldest among same priority).
        # We need to track insertion order. Let's use a list of job_ids in insertion order.
        # Actually, we didn't track insertion order separately. Let's use a list.
        # Re-think: we need FIFO within same priority. We'll keep a separate list for order.
        # Let's refactor: use a list to maintain insertion order.

        # Since the current implementation uses a dict without explicit insertion order tracking
        # beyond dict's natural order, and Python dicts do preserve insertion order, we can rely
        # on that. But to be safe and explicit, let's sort by (-priority, insertion_index).
        # We need to track insertion index. Let's add a counter.

        # Actually, let me just sort the jobs by (-priority, index) where index is insertion order.
        # We'll reconstruct from the dict items, but we need insertion order. Python 3.7+ dicts
        # preserve insertion order, so list(self._jobs.values()) gives us insertion order.
        # So we can enumerate to get the index.

        jobs_list = list(self._jobs.values())
        if not jobs_list:
            return None
        # Assign index based on current order in the dict (which is insertion order)
        indexed_jobs = [(i, job) for i, job in enumerate(jobs_list)]
        # Sort by priority descending, then by index ascending
        indexed_jobs.sort(key=lambda x: (-x[1].priority, x[0]))
        next_job = indexed_jobs[0][1]
        return (next_job.id, next_job.data)