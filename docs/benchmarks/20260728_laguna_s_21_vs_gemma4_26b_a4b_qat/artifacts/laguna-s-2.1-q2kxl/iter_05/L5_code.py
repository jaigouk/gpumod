from dataclasses import dataclass
import heapq
from typing import Callable
from collections import deque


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
        self._queues = {}
        self._heap = []

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        queue = self._queues.get(priority)
        if queue is None:
            queue = deque()
            self._queues[priority] = queue
            heapq.heappush(self._heap, -priority)
        queue.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for queue in self._queues.values():
            for job in queue:
                if job.id == job_id:
                    retry = RetryPolicy()
                    success, _ = retry.run(processor, job.data)
                    return success
        return False

    def get_next_job(self) -> tuple[str, dict] | None:
        while self._heap:
            priority = -heapq.heappop(self._queue_heap)
            queue = self._queues.get(priority)
            if queue:
                job = queue.popleft()
                if not job.retries:
                    return (job.id, job.data)
        return None