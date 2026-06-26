from dataclasses import dataclass
from typing import Callable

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
        for _ in range(self.max_attempts):
            attempts += 1
            try:
                fn(data)
                return (True, attempts)
            except Exception:
                if attempts >= self.max_attempts:
                    return (False, attempts)
        return (False, attempts)

class JobQueue:
    def __init__(self):
        self._queue: list[tuple[Job, int]] = []
        self._counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._queue.append((job, self._counter))
        self._counter += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        target_idx = None
        for i, (job, _) in enumerate(self._queue):
            if job.id == job_id:
                target_idx = i
                break
        if target_idx is None:
            return False
        success, _ = RetryPolicy().run(processor, self._queue[target_idx][0].data)
        if success:
            self._queue.pop(target_idx)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._queue:
            return None
        self._queue.sort(key=lambda x: (-x[0].priority, x[1]))
        job, _ = self._queue.pop(0)
        return (job.id, job.data)