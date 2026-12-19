import heapq

class JobQueue:
    def __init__(self):
        # Use a heap to store jobs. 
        # Elements are stored as: (-priority, insertion_order, name, data)
        # Negative priority is used because heapq is a min-heap and we want higher priority first.
        self.queue = []
        self.counter = 0

    def add_job(self, name: str, data: dict, priority: int = 0):
        # Use self.counter to maintain FIFO order for jobs with the same priority.
        # heapq will compare the counter if priorities are equal.
        heapq.heappush(self.queue, (-priority, self.counter, name, data))
        self.counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.queue:
            return None

        priority_neg, _, name, data = heapq.heappop(self.queue)
        return (name, data)