import heapq
import time
from collections import deque
from typing import Optional, Tuple, Dict, Any

class JobQueue:
    def __init__(self):
        # Min-heap for priorities (negated to simulate max-heap for higher priorities)
        self._heap: list = []
        # Counter to maintain FIFO order for jobs with the same priority
        self._counter: int = 0

    def _make_job_key(self, job_data: dict, priority: int) -> tuple:
        # Negate priority so higher priority = smaller value in min-heap
        # Use counter as tiebreaker for FIFO
        return (-priority, self._counter, time.time(), job_data)

    def add_job(self, job_id: str, job_data: dict, priority: int = 0) -> None:
        heapq.heappush(self._heap, self._make_job_key(job_data, priority))
        self._counter += 1

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self._heap:
            return None

        _, _, _, job_data = heapq.heappop(self._heap)
        # Extract job_id if it exists in the stored data, otherwise use a placeholder
        job_id = job_data.get('_id', 'unnamed')
        return (job_id, job_data)


# Example usage (as described in requirements):
if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)

    job = queue.get_next_job()
    print(job)  # Should return critical job first