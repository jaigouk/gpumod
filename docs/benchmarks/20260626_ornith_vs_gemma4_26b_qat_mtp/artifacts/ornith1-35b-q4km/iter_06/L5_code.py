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
    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        for attempt in range(1, self.max_attempts + 1):
            try:
                fn(data)
                return (True, attempt)
            except Exception:
                continue
        return (False, self.max_attempts)

class JobQueue:
    def __init__(self):
        self._queue: list[tuple[int, int, str, dict]] = []
        self._counter = 0
        self._retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._counter += 1
        heapq.heappush(self._queue, (-priority, self._counter, job_id, data))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._queue:
            return None
        _, _, job_id, data = heapq.heappop(self._queue)
        return (job_id, data)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        target_data = None
        for _, _, jid, data in self._queue:
            if jid == job_id:
                target_data = data
                break
        if target_data is None:
            return False
        success, _ = self._retry_policy.run(processor, target_data)
        self._queue = [t for t in self._queue if t[2] != job_id]
        return success