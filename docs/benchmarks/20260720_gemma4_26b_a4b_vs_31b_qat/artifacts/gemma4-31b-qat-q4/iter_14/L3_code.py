import heapq

class JobQueue:
    def __init__(self):
        self._queue = []
        self._index = 0

    def add_job(self, name: str, data: dict, priority: int = 0):
        # Use -priority for max-heap behavior with heapq (min-heap)
        # Use self._index to maintain FIFO order for same priorities
        heapq.heappush(self._queue, (-priority, self._index, (name, data)))
        self._index += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._queue:
            return None

        # Pop the element with the lowest priority value (highest actual priority)
        _, _, job_details = heapq.heappop(self._queue)
        return job_details