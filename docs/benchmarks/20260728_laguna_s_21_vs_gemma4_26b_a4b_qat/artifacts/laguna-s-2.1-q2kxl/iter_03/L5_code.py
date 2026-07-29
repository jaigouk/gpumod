from dataclasses import dataclass, field
import heapq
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
        while attempts < self.max_attempts:
            try:
                fn(data)
                return (True, attempts + 1)
            except Exception:
                attempts += 1
        return (False, attempts)


class JobQueue:
    def __init__(self):
        self._heap: list[tuple[int, int, Job]] = []
        self._counter: int = 0
        self._jobs_by_id: dict[str, Job] = {}

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if job_id in self._jobs_by_id:
            raise ValueError(f"Job with id '{job_id}' already exists")
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs_by_id[job_id] = job
        heapq.heappush(self._heap, (priority, self._counter, job))
        self._counter += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs_by_id:
            raise KeyError(f"No job found with id '{job_id}'")
        job = self._jobs_by_id[job_id]
        policy = RetryPolicy(max_attempts=4)
        success, _ = policy.run(processor, job.data)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        while self._heap:
            priority, counter, job = heapq.heappop(self._heap)
            if job.id in self._jobs_by_id and (
                job.priority == priority
                and self._jobs_by_id[job.id] is job
            ):
                del self._jobs_by_id[job.id]
                return (job.id, job.data)
        return None