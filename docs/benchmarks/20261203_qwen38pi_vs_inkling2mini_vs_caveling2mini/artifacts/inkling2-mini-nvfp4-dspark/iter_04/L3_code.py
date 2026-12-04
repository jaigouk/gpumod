import heapq
from itertools import count


class JobQueue:
    def __init__(self):
        self._jobs = []
        self._counter = count()

    def add_job(self, job_name: str, job_data: dict, priority: int = 0) -> None:
        heapq.heappush(self._jobs, (-priority, next(self._counter), job_name, job_data))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        _, _, job_name, job_data = heapq.heappop(self._jobs)
        return job_name, job_data