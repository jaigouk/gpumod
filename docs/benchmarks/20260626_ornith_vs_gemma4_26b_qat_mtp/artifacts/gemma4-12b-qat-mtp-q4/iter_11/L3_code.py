import heapq

class JobQueue:
    def __init__(self):
        self.queue = []
        self.counter = 0

    def add_job(self, name: str, data: dict, priority: int = 0):
        # Use a min-heap. To ensure higher priority numbers are processed first,
        # we store the priority as a negative number.
        # The counter ensures that jobs with the same priority follow FIFO order.
        heapq.heappush(self.queue, (-priority, self.counter, name, data))
        self.counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.queue:
            return None

        priority_neg, count, name, data = heapq.heappop(self.queue)
        return (name, data)