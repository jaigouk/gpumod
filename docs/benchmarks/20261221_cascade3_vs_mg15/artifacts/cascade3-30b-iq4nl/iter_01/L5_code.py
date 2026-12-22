import heapq
from dataclasses import dataclass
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
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                if attempts == self.max_attempts:
                    return False, attempts
        return False, attempts

class JobQueue:
    def __init__(self):
        self._jobs = {}
        self._sequence = 0
        self._retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs[job_id] = (priority, self._sequence, data)
        self._sequence += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None

        sorted_ids = sorted(
            self._jobs.keys(), 
            key=lambda jid: (-self._jobs[jid][0], self._jobs[jid][1])
        )
        next_id = sorted_ids[0]
        return next_id, self._jobs[next_id][2]

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False

        priority, seq, data = self._jobs[job_id]
        success, attempts = self._retry_policy.run(processor, data)

        if success:
            del self._jobs[job_id]
            return True
        return False