import collections
from typing import Optional, Tuple, Dict

class JobQueue:
    def __init__(self):
        self._queues: Dict[int, collections.deque] = {}

    def add_job(self, name: str, data: Dict, priority: int = 0) -> None:
        if priority not in self._queues:
            self._queues[priority] = collections.deque()
        self._queues[priority].append((name, data))

    def get_next_job(self) -> Optional[Tuple[str, Dict]]:
        if not self._queues:
            return None
        max_priority = max(self._queues.keys())
        job = self._queues[max_priority].popleft()
        if not self._queues[max_priority]:
            del self._queues[max_priority]
        return job