import heapq

class JobQueue:
    def __init__(self):
        self._queue = []
        self._count = 0

    def add_job(self, name: str, data: dict, priority: int = 0):
        # Use negative priority for max-heap behavior (higher number = higher priority)
        # Use self._count to maintain FIFO order for identical priorities
        heapq.heappush(self._queue, (-priority, self._count, (name, data)))
        self._count += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._queue:
            return None

        # Pop the item with the smallest value (-priority, then count)
        _, _, job = heapq.heappop(self._queue)
        return job