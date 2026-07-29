import heapq
from typing import Optional, Tuple, Dict, Any

class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0  # For FIFO ordering of same priority jobs

    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> None:
        """Add a job to the queue with optional priority (default=0)."""
        heapq.heappush(self._heap, (-priority, self._counter, job_id, payload))
        self._counter += 1

    def get_next_job(self) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Get the highest priority job, returns (job_id, payload) or None if empty."""
        if not self._heap:
            return None

        _, _, job_id, payload = heapq.heappop(self._heap)
        return (job_id, payload)