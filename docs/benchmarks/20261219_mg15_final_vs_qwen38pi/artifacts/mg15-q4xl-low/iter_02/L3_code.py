Implement priority-based job scheduling... Need explore files? Probably no context. Need guess JobQueue existing? Search filesystem?

Building your priority queue — higher priorities first, FIFO within each level.import heapq
from collections import deque
from typing import Any


class JobQueue:
    def __init__(self):
        self._jobs: list[tuple[int, int, str, dict]] = []
        self._counter = 0

    def add_job(self, job_id: str, payload: dict, priority: int = 0):
        heapq.heappush(self._jobs, (-priority, self._counter, job_id, payload))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        _, _, job_id, payload = heapq.heappop(self._jobs)
        return (job_id, payload)

    def __len__(self):
        return len(self._jobs)

    def is_empty(self) -> bool:
        return len(self._jobs) == 0