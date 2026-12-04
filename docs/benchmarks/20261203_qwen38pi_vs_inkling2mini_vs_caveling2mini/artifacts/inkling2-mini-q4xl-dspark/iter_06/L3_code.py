from heapq import heappush, heappop
from itertools import count

class JobQueue:
    def __init__(self):
        self._jobs = []
        self._sequence = count()

    def add_job(self, job: str, payload: dict, priority: int = 0) -> None:
        heappush(self._jobs, (-priority, next(self._sequence), job, payload))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        _, _, job, payload = heappop(self._jobs)
        return job, payload