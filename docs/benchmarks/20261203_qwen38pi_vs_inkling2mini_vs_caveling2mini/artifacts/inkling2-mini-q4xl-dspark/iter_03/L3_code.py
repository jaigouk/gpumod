import heapq
import itertools


class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = itertools.count()

    def add_job(self, job_name, data, priority=0):
        heapq.heappush(
            self._heap,
            (-priority, next(self._counter), job_name, data)
        )

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, job_name, data = heapq.heappop(self._heap)
        return job_name, data