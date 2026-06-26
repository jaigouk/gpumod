from collections import deque
from typing import Optional, Tuple


class JobQueue:
    def __init__(self):
        self._queues: dict[int, deque] = {}

    def add_job(self, job_name: str, payload: dict, priority: int = 0) -> None:
        if priority not in self._queues:
            self._queues[priority] = deque()
        self._queues[priority].append((job_name, payload))

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        for priority in sorted(self._queues.keys(), reverse=True):
            if self._queues[priority]:
                return self._queues[priority].popleft()
        return None