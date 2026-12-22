import heapq
from dataclasses import dataclass
from typing import Callable, Optional, Tuple, Dict, List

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
            try:
                fn(data)
                return True, attempts + 1
            except Exception:
                attempts += 1
        return False, self.max_attempts

class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Job] = {}
        self._heap: List[Tuple[int, int, Job]] = []
        self._counter: int = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        job = Job(id=job_id, data=data, priority=priority)
        self._jobs[job_id] = job
        # heapq is a min-heap, so we store negative priority for max-priority behavior
        # Counter ensures FIFO order for jobs with the same priority
        heapq.heappush(self._heap, (-job.priority, self._counter, job))
        self._counter += 1

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if not job:
            return False

        policy = RetryPolicy(max_attempts=job.retries + 1)
        success, _ = policy.run(processor, job.data)

        if success:
            self._jobs.pop(job_id, None)
            # Remove from heap while maintaining heap property
            self._heap = [item for item in self._heap if item[2] != job]
            heapq.heapify(self._heap)
            return True
        return False

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self._heap:
            return None
        _, _, job = heapq.heappop(self._heap)
        return job.id, job.data