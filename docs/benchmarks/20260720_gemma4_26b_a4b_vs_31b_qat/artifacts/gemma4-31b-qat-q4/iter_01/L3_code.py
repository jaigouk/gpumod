import heapq

class JobQueue:
    def __init__(self):
        self._queue = []
        self._index = 0

    def add_job(self, name: str, data: dict, priority: int = 0):
        # We use -priority because heapq is a min-heap, but we need a max-priority queue.
        # self._index ensures FIFO order for jobs with the same priority.
        heapq.heappush(self._queue, (-priority, self._index, (name, data)))
        self._index += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._queue:
            return None
        # Pop the element with the smallest first value (highest priority)
        _, _, job = heapq.heappop(self._queue)
        return job