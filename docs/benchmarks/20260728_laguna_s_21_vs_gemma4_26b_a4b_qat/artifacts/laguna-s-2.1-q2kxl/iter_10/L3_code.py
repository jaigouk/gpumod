import heapq
from typing import Dict, Tuple, Optional

class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0

    def add_job(self, job_id: str, job_info: Dict, priority: int = 0) -> None:
        # Use negative priority to reverse the heap order (higher priority first)
        heapq.heappush(self._heap, (-priority, self._counter, job_id, job_info))
        self._counter += 1

    def get_next_job(self) -> Optional[Tuple[str, Dict]]:
        if not self._heap:
            return None
        # Extract the job with highest priority and FIFO order maintained
        _, _, job_id, job_info = heapq.heappop(self._heap)
        return (job_id, job_info)