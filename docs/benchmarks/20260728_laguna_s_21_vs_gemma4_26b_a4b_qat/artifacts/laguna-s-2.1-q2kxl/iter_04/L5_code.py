from dataclasses import dataclass
from collections import deque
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
        attempts_made = 0
        for _ in range(self.max_attempts):
            attempts_made += 1
            try:
                fn(data)
                return True, attempts_made
            except Exception:
                continue
        return False, attempts_made


class JobQueue:
    def __init__(self):
        self._priority_queues = {}
        self._retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if priority not in self._priority_queues:
            self._priority_queues[priority] = deque()
        self._priority_queues[priority].append(Job(job_id, data, priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        # Find and remove the job from queues
        job_to_process = None
        for priority in sorted(self._priority_queues.keys()):
            queue = self._priority_queues[priority]
            for i, job in enumerate(queue):
                if job.id == job_id:
                    job_to_process = queue[i]
                    del queue[i]
                    # Clean up empty queues
                    if not queue and priority in self._priority_queues:
                        del self._priority_queues[priority]
                    break
            if job_to_process is not None:
                break

        if job_to_process is None:
            return False

        success, _ = self._retry_policy.run(processor, job_to_process.data)
        return success

    def get_next_job(self) -> tuple[str, dict] | None:
        for priority in sorted(self._priority_queues.keys()):
            if self._priority_queues[priority]:
                job = self._priority_queues[priority].popleft()
                # Clean up empty queues
                if not self._priority_queues[priority]:
                    del self._priority_queues[priority]
                return job.id, job.data
        return None