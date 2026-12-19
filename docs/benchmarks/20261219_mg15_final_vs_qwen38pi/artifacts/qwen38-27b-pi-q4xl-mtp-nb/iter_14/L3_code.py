import heapq
from collections import defaultdict


class JobQueue:
    def __init__(self):
        self._counter = 0
        self._heap = []  # (priority_negated, counter, job_id, job_data)
        self._jobs = {}  # job_id -> (job_data, priority)

    def add_job(self, job_id: str, job_data: dict, priority: int = 0) -> None:
        """Add a job to the queue with an optional priority level."""
        if job_id in self._jobs:
            raise ValueError(f"Job '{job_id}' already exists in the queue")

        self._jobs[job_id] = (job_data, priority)
        # Use negative priority so higher priority comes first in min-heap
        heapq.heappush(self._heap, (-priority, self._counter, job_id))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        """Get the highest priority job (FIFO for same priority)."""
        if not self._heap:
            return None

        while self._heap:
            neg_priority, counter, job_id = heapq.heappop(self._heap)
            if job_id in self._jobs:
                job_data, priority = self._jobs.pop(job_id)
                return (job_id, job_data)

        return None

    def __len__(self) -> int:
        return len(self._jobs)

    def is_empty(self) -> bool:
        return len(self._jobs) == 0