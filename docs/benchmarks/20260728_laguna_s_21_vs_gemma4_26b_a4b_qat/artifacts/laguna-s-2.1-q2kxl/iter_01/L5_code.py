from dataclasses import dataclass
import heapq
from typing import Callable, Optional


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
            try:
                fn(data)
                return True, attempt
            except Exception:
                attempts_made = attempt
                if attempt == self.max_attempts:
                    break
        return False, attempts_made


class JobQueue:
    def __init__(self):
        self._queue: list[tuple[int, int, str, dict]] = []
        self._counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        heapq.heappush(self._queue, (priority, self._counter, job_id, data))
        self._counter += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        retry_policy = RetryPolicy()
        success, _ = retry_policy.run(processor, None)
        return success

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._queue:
            return None
        _, _, job_id, data = heapq.heappop(self._queue)
        return job_id, data