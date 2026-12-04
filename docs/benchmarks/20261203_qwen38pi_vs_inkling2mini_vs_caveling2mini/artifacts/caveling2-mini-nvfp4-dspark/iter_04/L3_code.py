import heapq
import itertools


class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = itertools.count()

    def add_job(self, job_id, metadata, priority=0):
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id, metadata))

    def get_next_job(self):
        if not self._heap:
            return None
        _, _, job_id, metadata = heapq.heappop(self._heap)
        return job_id, metadata