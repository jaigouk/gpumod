import heapq
from collections import defaultdict


class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Add a job to the queue with an optional priority.

        Higher priority values are processed first.
        Jobs with the same priority maintain FIFO order.
        """
        # Use negative priority so that higher priority comes first in min-heap
        heapq.heappush(self._heap, (-priority, self._counter, job_id, data))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        """Get the highest priority job from the queue.

        Returns a tuple of (job_id, data) or None if queue is empty.
        """
        if not self._heap:
            return None
        _, _, job_id, data = heapq.heappop(self._heap)
        return (job_id, data)

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return len(self._heap) > 0