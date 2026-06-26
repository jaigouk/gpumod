import heapq

class JobQueue:
    def __init__(self):
        self.queue = []
        self.count = 0

    def add_job(self, name: str, data: dict, priority: int = 0):
        # Use -priority because heapq is a min-heap, but we want higher numbers first
        # The count ensures FIFO order for jobs with the same priority
        heapq.heappush(self.queue, (-priority, self.count, name, data))
        self.count += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.queue:
            return None
        _, _, name, data = heapq.heappop(self.queue)
        return (name, data)