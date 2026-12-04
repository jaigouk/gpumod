from itertools import count
import heapq


class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = count()

    def add_job(self, job_id, data, priority=0):
        heapq.heappush(
            self._heap,
            (-priority, next(self._counter), job_id, data)
        )

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None

        _, _, job_id, data = heapq.heappop(self._heap)
        return job_id, data