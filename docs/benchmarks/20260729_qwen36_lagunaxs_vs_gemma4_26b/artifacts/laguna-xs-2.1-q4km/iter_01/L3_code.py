import heapq

class JobQueue:
    def __init__(self):
        self.heap = []
        self.counter = 0

    def add_job(self, name: str, data: dict, priority: int = 0) -> None:
        entry = (-priority, self.counter, name, data)
        heapq.heappush(self.heap, entry)
        self.counter += 1

    def get_next_job(self):
        if not self.heap:
            return None
        priority, _, name, data = heapq.heappop(self.heap)
        return (name, data)