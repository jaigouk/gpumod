from dataclasses import dataclass
import heapq
from typing import Callable, Any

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
                return True, attempts + 1
            except Exception:
                attempts += 1
        return False, attempts

class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0  # For FIFO ordering within same priority

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._counter += 1
        heapq.heappush(self._heap, (priority, self._counter, job_id, data))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        # Find the job (inefficient in this simple implementation)
        for priority, order, jid, data in self._heap:
            if jid == job_id:
                retry_policy = RetryPolicy()
                success, _ = retry_policy.run(processor, data)
                return success
        return False

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        priority, order, job_id, data = heapq.heappop(self._heap)
        return (job_id, data)