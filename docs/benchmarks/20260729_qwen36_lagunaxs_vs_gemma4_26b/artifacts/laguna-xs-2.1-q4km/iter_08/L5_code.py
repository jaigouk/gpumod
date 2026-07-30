from dataclasses import dataclass
import heapq
from typing import Callable, Dict, Tuple

@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0

class RetryPolicy:
    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> Tuple[bool, int]:
        for attempts in range(1, self.max_attempts + 1):
            try:
                fn(data)
                return (True, attempts)
            except Exception:
                continue
        return (False, self.max_attempts)

class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Job] = {}
        self._heap: list = []
        self._counter: int = 0
        self.policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        new_job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = new_job
        entry = (-priority, self._counter, new_job)
        heapq.heappush(self._heap, entry)
        self._counter += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False
        job = self._jobs[job_id]
        success, _ = self.policy.run(processor, job.data)
        return success

    def get_next_job(self) -> Tuple[str, dict] | None:
        if not self._heap:
            return None
        entry = heapq.heappop(self._heap)
        job: Job = entry[2]
        return (job.id, job.data)