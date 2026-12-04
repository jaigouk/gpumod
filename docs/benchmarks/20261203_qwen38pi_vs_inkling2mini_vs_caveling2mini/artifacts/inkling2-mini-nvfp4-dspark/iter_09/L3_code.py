from heapq import heappop, heappush

class JobQueue:
    def __init__(self):
        self._jobs = []
        self._counter = 0

    def add_job(self, job_id: str, payload: dict, priority: int = 0):
        heappush(self._jobs, (-priority, self._counter, job_id, payload))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        _, _, job_id, payload = heappop(self._jobs)
        return job_id, payload