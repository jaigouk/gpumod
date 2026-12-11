import heapq
from collections import defaultdict


class JobQueue:
    def __init__(self):
        self._jobs = []  # min-heap of (-priority, sequence, job_id, job_data)
        self._sequence = 0
        self._job_map = {}  # job_id -> (index_in_heap, ...) for removal if needed

    def add_job(self, job_id: str, job_data: dict, priority: int = 0):
        """Add a job to the queue with an optional priority.

        Args:
            job_id: Unique identifier for the job
            job_data: Dictionary containing job details
            priority: Priority level (0=Normal, 1=High, 2=Critical). Higher is processed first.
        """
        # Use negative priority so that higher priority comes first in min-heap
        entry = (-priority, self._sequence, job_id, job_data)
        heapq.heappush(self._jobs, entry)
        self._sequence += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        """Get and remove the highest priority job from the queue.

        Returns:
            A tuple of (job_id, job_data) if a job exists, None otherwise.
        """
        if not self._jobs:
            return None
        neg_priority, seq, job_id, job_data = heapq.heappop(self._jobs)
        return (job_id, job_data)

    def __len__(self):
        return len(self._jobs)

    def is_empty(self) -> bool:
        return len(self._jobs) == 0