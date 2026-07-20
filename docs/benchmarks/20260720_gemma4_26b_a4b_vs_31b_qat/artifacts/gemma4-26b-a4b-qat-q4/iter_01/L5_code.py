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

    def run(self, fn: Callable, data: dict) -> tuple[bool, int]:
        attempts_made = 0
        for attempt in range(1, self.max_attempts + 1):
            attempts_made = attempt
            try:
                fn(data)
                return True, attempts_made
            except Exception:
                continue
        return False, attempts_made

class JobQueue:
    def __init__(self):
        self._jobs: dict[str, Job] = {}
        self._heap = []
        self._counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        # Use -priority for max-heap behavior; self._counter ensures FIFO for equal priorities
        heapq.heappush(self._heap, (-priority, self._counter, job_id))
        self._counter += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if not job:
            return False

        policy = RetryPolicy()
        success, attempts_made = policy.run(processor, job.data)

        if success:
            del self._jobs[job_id]
            return True
        else:
            job.retries += attempts_made
            return False

    def get_next_job(self) -> tuple[str, dict] | None:
        while self._heap:
            # Peek at the top of the heap
            _, _, job_id = self._heap[0]

            # If the job still exists in our registry, it's the next valid job
            if job_id in self._jobs:
                job = self._jobs[job_id]
                return job.id, job.data
            else:
                # Job was processed or removed; clean up the stale entry from the heap
                heapq.heappop(self._heap)

        return None