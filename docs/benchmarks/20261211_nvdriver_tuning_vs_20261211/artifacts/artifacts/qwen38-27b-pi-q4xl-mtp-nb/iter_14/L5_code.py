from dataclasses import dataclass, field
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
        for attempt in range(1, self.max_attempts + 1):
            attempts = attempt
            try:
                fn(data)
                return (True, attempts)
            except Exception:
                continue
        return (False, attempts)


class JobQueue:
    def __init__(self):
        self._jobs: list[Job] = []
        self._retry_policy = RetryPolicy()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append(Job(id=job_id, data=data, priority=priority))

    def process_job(self, job_id: str, processor: Callable) -> bool:
        for job in self._jobs:
            if job.id == job_id:
                success, _ = self._retry_policy.run(processor, job.data)
                return success
        raise ValueError(f"Job with id {job_id} not found")

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Find the highest priority (assuming higher number = higher priority, or lower? Let's assume higher number is higher priority based on common convention, but the problem says "highest-priority job". Let's assume higher priority value means it should be processed first. If priority 0 is default and we want to process more important ones first, typically higher number = higher priority. However, sometimes lower number = higher priority (like P1, P2). The problem doesn't specify. Let's look at standard conventions. Often in job queues, higher priority value means it jumps the queue. Let's assume higher int = higher priority. If the user meant otherwise, they would have specified. But wait, if I sort by priority descending, and within same priority FIFO, that makes sense.
        # Actually, let's re-read: "highest-priority job". In many systems, priority 1 is highest, priority 10 is lowest. In others, priority 10 is highest. Without explicit instruction, I'll assume higher numerical value = higher priority because it's a common default in simple implementations where you might want to boost importance by increasing the number. However, if I look at `priority: int = 0`, and if we want "highest" to be processed first, sorting descending by priority is a safe bet for "higher number = more important".
        # Let's sort by priority descending, then by insertion order (FIFO).
        # To maintain FIFO within same priority, we need to track insertion order or use stable sort. Python's sort is stable. So if we just filter and pick the first one with max priority, that preserves FIFO for that priority level.

        max_priority = max(job.priority for job in self._jobs)
        # Find the first job (in list order, which is insertion order) with max_priority
        for job in self._jobs:
            if job.priority == max_priority:
                return (job.id, job.data)
        return None