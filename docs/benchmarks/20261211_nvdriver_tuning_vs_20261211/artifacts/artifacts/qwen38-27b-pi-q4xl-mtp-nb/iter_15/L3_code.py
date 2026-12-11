import heapq
from collections import defaultdict


class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        # Higher priority means it should be processed first.
        # heapq is a min-heap, so we negate the priority to make higher priority come first.
        # For same priority, use counter to maintain FIFO order (lower counter first).
        self._counter += 1
        heapq.heappush(self._heap, (-priority, self._counter, job_id, data))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, job_id, data = heapq.heappop(self._heap)
        return (job_id, data)