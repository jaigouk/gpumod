import heapq
from collections import deque


class JobQueue:
    def __init__(self):
        self._counter = 0
        self._heap = []  # heap of (-priority, counter, job_id, data)

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Add a job to the queue with an optional priority.

        Args:
            job_id: Unique identifier for the job.
            data: Job data as a dictionary.
            priority: Priority level (0=Normal, 1=High, 2=Critical). Higher is processed first.
        """
        entry = (-priority, self._counter, job_id, data)
        heapq.heappush(self._heap, entry)
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        """Get the highest priority job from the queue.

        Returns:
            A tuple of (job_id, data) for the next job to process, or None if queue is empty.
        """
        if not self._heap:
            return None
        _, _, job_id, data = heapq.heappop(self._heap)
        return (job_id, data)

    def __len__(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return not self._heap