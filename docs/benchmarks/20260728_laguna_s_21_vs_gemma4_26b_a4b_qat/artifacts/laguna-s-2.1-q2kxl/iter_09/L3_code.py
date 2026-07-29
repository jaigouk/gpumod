import heapq
from typing import Dict, Tuple, Optional

class JobQueue:
    def __init__(self):
        self.priority_queue: list[Tuple[int, int, str, dict]] = []
        self.counter = 0

    def add_job(self, job_id: str, params: Dict, priority: int = 0) -> None:
        # Higher priority values are considered higher priority (e.g., 2 > 1 > 0)
        heapq.heappush(self.priority_queue, (-priority, self.counter, job_id, params))
        self.counter += 1

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self.priority_queue:
            return None
        priority, _, job_id, params = heapq.heappop(self.priority_queue)
        return (job_id, params)