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
    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable[[Any], Any], data: Any) -> tuple[bool, int]:
        attempts_made = 0
        for attempt in range(self.max_attempts):
            try:
                fn(data)
                return (True, attempts_made + 1)
            except Exception:
                attempts_made = attempt + 1
        return (False, attempts_made)


class JobQueue:
    def __init__(self):
        self._heap: list[tuple[int, int, Job]] = []
        self._counter = 0  # FIFO tie-breaker counter

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        heapq.heappush(self._heap, (priority, self._counter, job))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        priority, _, job = heapq.heappop(self._heap)
        return (job.id, job.data)

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        retry_policy = RetryPolicy()
        success, attempts = retry_policy.run(processor, job_id)
        return success