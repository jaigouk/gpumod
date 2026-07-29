import heapq
from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = []  # (priority, sequence, job_id, args)
        self._sequence = 0  # Counter to maintain FIFO order within same priority

    def add_job(self, job_id: str, args: dict, priority: int = 0) -> None:
        """Add a job to the queue with specified priority.

        Args:
            job_id: Identifier for the job
            args: Arguments for the job
            priority: Priority level (0=normal, 1=high, 2=critical)
        """
        # Use negative priority for max-heap behavior, sequence maintains FIFO order within same priority
        heapq.heappush(self._queue, (-priority, self._sequence, job_id, args))
        self._sequence += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        """Get the highest priority job from the queue.

        Returns:
            Tuple of (job_id, args) for the next job, or None if queue is empty
        """
        if not self._queue:
            return None

        _, _, job_id, args = heapq.heappop(self._queue)
        return (job_id, args)