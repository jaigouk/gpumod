import heapq
from collections import deque
from typing import Optional, Tuple, Any, Dict


class Job:
    def __init__(self, job_id: str, payload: Dict[str, Any], priority: int):
        self.job_id = job_id
        self.payload = payload
        self.priority = priority
        # For FIFO within same priority: use counter as tiebreaker
        self.arrival_order = 0

    def __lt__(self, other):
        # Higher priority = smaller in heap (we negate)
        if self.priority != other.priority:
            return self.priority > other.priority  # Higher priority comes first, but heapq is min-heap so we invert
        return self.arrival_order < other.arrival_order  # FIFO for same priority


class JobQueue:
    def __init__(self):
        self._heap: list[Job] = []
        self._counter = 0

    def add_job(self, job_id: str, payload: Dict[str, Any], priority: int = 0):
        job = Job(job_id, payload, priority)
        heapq.heappush(self._heap, job)
        self._counter += 1  # Not strictly needed for ordering in heap but for tracking

    def get_next_job(self) -> Optional[Tuple[str, Dict[str, Any]]]:
        if not self._heap:
            return None
        job = heapq.heappop(self._heap)
        return (job.job_id, job.payload)