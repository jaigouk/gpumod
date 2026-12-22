import heapq
import itertools

class JobQueue:
    def __init__(self):
        self.queue = []
        self.counter = itertools.count()

    def add_job(self, name: str, data: dict, priority: int = 0):
        # Use negative priority because heapq is a min-heap 
        # and we want higher numbers to be processed first.
        # Use counter to maintain FIFO order for same priority levels.
        count = next(self.counter)
        heapq.heappush(self.queue, (-priority, count, name, data))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.queue:
            return None

        priority_neg, count, name, data = heapq.heappop(self.queue)
        return (name, data)