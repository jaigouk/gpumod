import heapq

class JobQueue:
    def __init__(self):
        self._queue = []
        self._count = 0

    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> None:
        entry = (-priority, self._count, job_id, payload)
        heapq.heappush(self._queue, entry)
        self._count += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._queue:
            return None
        priority, count, job_id, payload = heapq.heappop(self._queue)
        return (job_id, payload)