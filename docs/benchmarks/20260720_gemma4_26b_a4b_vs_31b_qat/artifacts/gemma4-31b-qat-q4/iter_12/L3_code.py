import heapq

class JobQueue:
    def __init__(self):
        self._queue = []
        self._count = 0

    def add_job(self, name: str, data: dict, priority: int = 0):
        # Use negative priority for max-heap behavior with heapq (min-heap)
        # Use self._count to maintain FIFO order for jobs with the same priority
        heapq.heappush(self._queue, (-priority, self._count, (name, data)))
        self._count += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._queue:
            return None

        # Pop the element with the lowest value (-priority, then count)
        _, _, job_data = heapq.heappop(self._queue)
        return job_data