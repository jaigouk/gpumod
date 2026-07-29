from dataclasses import dataclass
import heapq
from typing import Callable, Any
from collections import defaultdict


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
        for _ in range(self.max_attempts):
            attempts_made += 1
            try:
                fn(data)
                return (True, attempts_made)
            except Exception:
                continue
        return (False, attempts_made)


class JobQueue:
    def __init__(self):
        self._queue = []
        self._counter = 0  # For FIFO ordering within priority

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        heapq.heappush(self._queue, (priority, self._counter, job))
        self._counter += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for i in range(len(self._queue)):
            entry = self._queue[i]
            if entry[2].id == job_id:
                _, attempts = RetryPolicy().run(processor, entry[2].data)
                return attempts > 0 and _ is True
        return False

    def get_next_job(self) -> tuple[str, dict] | None:
        while self._queue:
            priority, counter, job = heapq.heappop(self._queue)
            return (job.id, job.data)
        return None