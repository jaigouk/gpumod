import heapq
from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = []
        self._counter = 0

    def add_job(self, job_id, payload, priority=0):
        heapq.heappush(self._queue, (-priority, self._counter, job_id, payload))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._queue:
            return None
        _, _, job_id, payload = heapq.heappop(self._queue)
        return (job_id, payload)