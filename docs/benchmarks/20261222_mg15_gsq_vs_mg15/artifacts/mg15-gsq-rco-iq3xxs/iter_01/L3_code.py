from heapq import heappush, heappop
from itertools import count


class JobQueue:
    def __init__(self):
        self._heap: list = []
        self._counter = count()

    def add_job(self, name: str, payload: dict, priority: int = 0):
        heappush(self._heap, (-priority, next(self._counter), name, payload))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, name, payload = heappop(self._heap)
        return (name, payload)