from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Any
import heapq

@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0

class RetryPolicy:
    def __init__(self, max_attempts: int =4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable[[dict], Any], data: dict) -> tuple[bool, int]:
        success = False
        attempts_made = 0
        for _ in range(self.max_attempts):
            attempts_made +=1
            try:
                fn(data)
                success = True
                break
            except:
                pass
        return (success, attempts_made )

class JobQueue:
    def __init__(self):
        self._jobs: dict[str, Job] = {}
        self._heap: list[tuple[int, int, str]] = []
        self._counter = 0
        self.retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int=0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        heapq.heappush(self._heap, ( -priority, self._counter, job_id ))
        self._counter +=1

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        job = self._jobs[job_id]
        success, _ = self.retry_policy.run(processor, job.data)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, __, job_id = heapq.heappop(self._heap)
        job = self._jobs[job_id]
        return (job_id, job.data )