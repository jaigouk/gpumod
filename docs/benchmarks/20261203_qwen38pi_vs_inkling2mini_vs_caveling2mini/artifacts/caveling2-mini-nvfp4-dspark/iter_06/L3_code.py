from heapq import heappush, heappop
from itertools import count


class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = count()

    def add_job(self, job_id, job_data, priority=0):
        heappush(self._heap, (-priority, next(self._counter), job_id, job_data))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, job_id, job_data = heappop(self._heap)
        return job_id, job_data