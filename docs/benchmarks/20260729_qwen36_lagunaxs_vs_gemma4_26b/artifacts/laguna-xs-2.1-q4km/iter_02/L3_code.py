import heapq

class JobQueue:
    def __init__(self):
        self.queue = []
        self.counter = 0

    def add_job(self, name: str, data: dict, priority: int = 0) -> None:
        entry = (-priority, self.counter, name, data)
        heapq.heappush(self.queue, entry)
        self.counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.queue:
            return None
        popped = heapq.heappop(self.queue)
        return (popped[2], popped[3])