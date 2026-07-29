from collections import deque
import heapq

class JobQueue:
    def __init__(self):
        self._priority_queues = {0: deque(), 1: deque(), 2: deque()}
        self._counter = 0  # For FIFO ordering within same priority

    def add_job(self, job_id: str, config: dict, priority: int = 0):
        if priority not in self._priority_queues:
            raise ValueError("Invalid priority level")
        self._priority_queues[priority].append((job_id, config))

    def get_next_job(self) -> tuple[str, dict] | None:
        # Process priorities in descending order (2 > 1 > 0)
        for priority_level in [2, 1, 0]:
            if self._priority_queues[priority_level]:
                return self._priority_queues[priority_level].popleft()
        return None