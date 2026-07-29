import heapq
from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = []  # heap-based priority queue
        self._counter = 0  # FIFO ordering counter
        self._priority_queues = {}  # dict mapping priority to deque for FIFO within same priority

    def add_job(self, job_id: str, payload: dict, priority: int = 0):
        if priority not in self._priority_queues:
            self._priority_queues[priority] = deque()
        self._counter += 1
        # Store (negative_priority for max-heap behavior, counter for FIFO)
        heapq.heappush(self._queue, (-priority, self._counter, job_id, payload))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._queue:
            return None
        neg_priority, _, job_id, payload = heapq.heappop(self._queue)
        return (job_id, payload)