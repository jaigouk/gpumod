import heapq
from collections import defaultdict


class JobQueue:
    def __init__(self):
        self._jobs = []
        self._counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        # Use negative priority for max-heap behavior (higher priority first)
        heapq.heappush(self._jobs, (-priority, self._counter, job_id, data))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        neg_priority, counter, job_id, data = heapq.heappop(self._jobs)
        return (job_id, data)