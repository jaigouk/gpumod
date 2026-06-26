from dataclasses import dataclass
from typing import Callable
import heapq


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return (True, attempts)
            except Exception:
                continue
        return (False, attempts)


class JobQueue:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._heap: list[tuple[int, int, str]] = []
        self._counter: int = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._counter += 1
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        heapq.heappush(self._heap, (-priority, self._counter, job_id))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.pop(job_id)
        self._heap = [
            (p, c, j) for p, c, j in self._heap if j != job_id
        ]
        policy = RetryPolicy()
        success, attempts = policy.run(processor, job.data)
        job.retries = attempts
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        neg_pri, _, job_id = heapq.heappop(self._heap)
        return (job_id, self._jobs[job_id].data)