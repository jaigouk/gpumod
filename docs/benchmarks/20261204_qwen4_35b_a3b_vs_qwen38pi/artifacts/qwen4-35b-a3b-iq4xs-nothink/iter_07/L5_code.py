from dataclasses import dataclass, field
from typing import Callable
import heapq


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
        attempts_made = 0
        for attempt in range(1, self.max_attempts + 1):
            attempts_made = attempt
            try:
                fn(data)
                return (True, attempts_made)
            except Exception:
                continue
        return (False, attempts_made)


class JobQueue:
    def __init__(self, retry_policy: RetryPolicy | None = None):
        self._heap: list[tuple[int, int, str, dict]] = []  # (-priority, insertion_order, id, data)
        self._jobs: dict[str, Job] = {}
        self._counter = 0
        self._retry_policy = retry_policy or RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        heapq.heappush(self._heap, (-priority, self._counter, job_id, data))
        self._counter += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        success, attempts_made = self._retry_policy.run(processor, job.data)
        job.retries += attempts_made
        if not success:
            del self._jobs[job_id]
            self._heap = [
                entry for entry in self._heap if entry[2] != job_id
            ]
            heapq.heapify(self._heap)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        while self._heap:
            neg_priority, _, job_id, data = heapq.heappop(self._heap)
            if job_id in self._jobs:
                del self._jobs[job_id]
                return (job_id, data)
        return None