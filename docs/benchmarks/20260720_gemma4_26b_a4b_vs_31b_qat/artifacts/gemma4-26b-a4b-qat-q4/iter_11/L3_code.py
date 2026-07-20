import heapq
import itertools

class JobQueue:
    def __init__(self):
        # The heap stores tuples: (-priority, arrival_order, name, data)
        # -priority allows us to use heapq (min-heap) as a max-priority queue
        # arrival_order ensures FIFO for jobs with the same priority
        self._heap = []
        self._counter = itertools.count()

    def add_job(self, name: str, data: dict, priority: int = 0):
        """
        Adds a job to the queue with a given priority.
        Higher priority values are processed first.
        """
        count = next(self._counter)
        heapq.heappush(self._heap, (-priority, count, name, data))

    def get_next_job(self) -> tuple[str, dict] | None:
        """
        Retrieves the highest priority job. 
        Returns (name, data) or None if the queue is empty.
        """
        if not self._heap:
            return None

        _, _, name, data = heapq.heappop(self._heap)
        return name, data