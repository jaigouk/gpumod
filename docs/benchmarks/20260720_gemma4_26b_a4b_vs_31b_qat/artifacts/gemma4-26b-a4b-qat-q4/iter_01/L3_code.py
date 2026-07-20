import heapq

class JobQueue:
    def __init__(self):
        self._queue = []
        self._counter = 0

    def add_job(self, name: str, data: dict, priority: int = 0):
        """
        Adds a job to the queue.
        Higher priority values are processed first.
        Identical priorities follow FIFO order.
        """
        # heapq is a min-heap, so we negate priority to simulate a max-heap.
        # self._counter ensures FIFO for items with the same priority.
        heapq.heappush(self._queue, (-priority, self._counter, name, data))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        """
        Retrieves the highest priority job.
        Returns None if the queue is empty.
        """
        if not self._queue:
            return None

        _, _, name, data = heapq.heappop(self._queue)
        return (name, data)