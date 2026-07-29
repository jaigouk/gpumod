from collections import deque
import heapq

class JobQueue:
    def __init__(self):
        self._queues = {0: deque(), 1: deque(), 2: deque()}
        self._counter = 0
        self._heap = []

    def add_job(self, job_id: str, params: dict, priority: int = 0):
        if priority not in [0, 1, 2]:
            raise ValueError("Priority must be 0 (normal), 1 (high), or 2 (critical)")

        entry = (-priority, self._counter, job_id, params)
        heapq.heappush(self._heap, entry)
        self._queues[priority].append((job_id, params))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None

        while self._heap:
            neg_priority, counter, job_id, params = heapq.heappop(self._heap)
            priority = -neg_priority

            # Check if this item is still valid (not already processed from deque)
            target_queue = self._queues[priority]
            if target_queue and target_queue[0] == (job_id, params):
                return (job_id, params)
        return None