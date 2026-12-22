import heapq
from dataclasses import dataclass, field
from typing import Callable, Any, Optional


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data: Any) -> tuple[bool, int]:
        attempts = 0
        for _ in range(self.max_attempts):
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                if attempts == self.max_attempts:
                    break
        return False, attempts


class JobQueue:
    def __init__(self):
        # Min-heap storing (-priority, counter, job_id, data)
        # Using counter for FIFO within same priority
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = 0
        self._retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        # Negate priority so that higher priority comes first (min-heap behavior)
        heapq.heappush(self._heap, (-priority, self._counter, job_id, data))
        self._counter += 1

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._heap:
            return None
        _, _, job_id, data = heapq.heappop(self._heap)
        return (job_id, data)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        attempts = 0
        max_attempts = self._retry_policy.max_attempts
        while attempts < max_attempts:
            attempts += 1
            try:
                processor(job_id)
                return True
            except Exception:
                if attempts == max_attempts:
                    break
        return False