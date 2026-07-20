import heapq
import itertools

class JobQueue:
    def __init__(self):
        self._queue = []
        self._counter = itertools.count()

    def add_job(self, name: str, data: dict, priority: int = 0) -> None:
        """
        Adds a job to the queue.
        Higher priority values are processed first.
        Identical priorities follow FIFO order.
        """
        # We use -priority because heapq is a min-heap, and we want higher numbers first.
        # self._counter ensures FIFO order for jobs with the same priority.
        heapq.heappush(self._queue, (-priority, next(self._counter), name, data))

    def get_next_job(self) -> tuple[str, dict] | None:
        """
        Returns the highest priority job as (name, data), or None if queue is empty.
        """
        if not self._queue:
            return None

        # Pop the element with the smallest (-priority, counter)
        _, _, name, data = heapqq.heappop(self._queue)
        return name, data