from collections import deque
import heapq

class JobQueue:
    def __init__(self):
        self._queue = []
        self._counter = 0  # For FIFO ordering within same priority

    def add_job(self, job_id: str, job_data: dict, priority: int = 0) -> None:
        # Use negative priority for max-heap behavior (higher priority first)
        # Counter ensures FIFO order for jobs with the same priority
        heapq.heappush(self._queue, (-priority, self._counter, job_id, job_data))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._queue:
            return None
        # Pop the highest priority job (lowest value due to negative priority)
        _, _, job_id, job_data = heapq.heappop(self._queue)
        return (job_id, job_data)