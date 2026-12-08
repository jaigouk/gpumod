import heapq
from collections import deque


class JobQueue:
    def __init__(self):
        self._priority_queue = []
        self._counter = 0  # For maintaining FIFO order within same priority

    def add_job(self, job_id: str, job_data: dict, priority: int = 0) -> None:
        # Negate priority to use min-heap as max-priority queue
        heapq.heappush(self._priority_queue, (-priority, self._counter, job_id, job_data))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._priority_queue:
            return None
        neg_priority, counter, job_id, job_data = heapq.heappop(self._priority_queue)
        return (job_id, job_data)