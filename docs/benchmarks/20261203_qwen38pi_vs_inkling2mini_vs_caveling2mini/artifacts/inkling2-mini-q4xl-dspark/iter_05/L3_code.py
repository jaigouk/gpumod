import heapq
import itertools


class JobQueue:
    def __init__(self):
        self._counter = itertools.count()
        self._heap = []

    def add_job(self, job_name, job_data, priority=0):
        heapq.heappush(
            self._heap,
            (-priority, next(self._counter), job_name, job_data),
        )

    def get_next_job(self):
        if not self._heap:
            return None
        _, _, job_name, job_data = heapq.heappop(self._heap)
        return job_name, job_data