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
            attempts += 1
            try:
                fn(data)
                return (True, attempts)
            except Exception:
                continue
        return (False, attempts)


class JobQueue:
    def __init__(self):
        self._queue = []  # heap of (−priority, insertion_index, job_id, data)
        self._counter = 0

    def add_job(
        self, job_id: str, data: dict, priority: int = 0
    ) -> None:
        heapq.heappush(
            self._queue,
            (-priority, self._counter, job_id, data),
        )
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._queue:
            return None
        _, _, job_id, data = heapq.heappop(self._queue)
        return (job_id, data)

    def process_job(
        self, job_id: str, processor: Callable
    ) -> bool:
        retry_policy = RetryPolicy()
        success, _ = retry_policy.run(processor, {"job_id": job_id})
        return success