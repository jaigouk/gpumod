import heapq
from typing import Optional


class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Add a job to the queue with an optional priority.

        Higher priority jobs are processed first.
        Jobs with the same priority maintain FIFO order.

        Args:
            job_id: Unique identifier for the job
            data: Job data/dictionary
            priority: Priority level (0=Normal, 1=High, 2=Critical)
        """
        # Use negative priority so that higher priority values come first in min-heap
        # Use counter as tiebreaker to maintain FIFO order for same priority
        heapq.heappush(self._heap, (-priority, self._counter, job_id, data))
        self._counter += 1

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        """Get the highest priority job from the queue.

        Returns:
            A tuple of (job_id, data) for the highest priority job, or None if queue is empty
        """
        if not self._heap:
            return None
        neg_priority, counter, job_id, data = heapq.heappop(self._heap)
        return (job_id, data)

    def is_empty(self) -> bool:
        """Check if the queue is empty."""
        return len(self._heap) == 0

    def __len__(self) -> int:
        return len(self._heap)