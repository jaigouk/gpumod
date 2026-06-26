from collections import deque
from typing import Optional


class JobQueue:
    def __init__(self):
        self._queues = {0: deque(), 1: deque(), 2: deque()}

    def add_job(self, name: str, data: dict, priority: int = 0) -> None:
        if priority not in self._queues:
            raise ValueError(f"Invalid priority: {priority}. Must be 0, 1, or 2.")
        self._queues[priority].append((name, data))

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        for priority in (2, 1, 0):
            if self._queues[priority]:
                return self._queues[priority].popleft()
        return None