import heapq
from typing import Any


class JobQueue:
    def __init__(self):
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter: int = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        # Use negative priority for min-heap to get max priority first
        # Counter ensures FIFO order for same priority
        heapq.heappush(self._heap, (-priority, self._counter, job_id, data))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, job_id, data = heapq.heappop(self._heap)
        return (job_id, data)

    def __len__(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return len(self._heap) == 0