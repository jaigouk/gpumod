from collections import deque
from typing import Optional

class JobQueue:
    def __init__(self):
        self._queues: dict[int, deque[tuple[str, dict]]] = {
            0: deque(),
            1: deque(),
            2: deque(),
        }

    def add_job(self, name: str, payload: dict, priority: int = 0) -> None:
        if priority not in self._queues:
            self._queues[priority] = deque()
        self._queues[priority].append((name, payload))

    def get_next_job(self) -> tuple[str, dict] | None:
        for priority in sorted(self._queues, reverse=True):
            if self._queues[priority]:
                return self._queues[priority].popleft()
        return None