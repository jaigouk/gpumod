import heapq

class JobQueue:
    def __init__(self):
        self.heap = []
        self.counter = 0

    def add_job(self, name, data, priority=0):
        entry = (-priority, self.counter, name, data)
        heapq.heappush(self.heap, entry)
        self.counter += 1

    def get_next_job(self):
        if not self.heap:
            return None
        neg_priority, count, name, data = heapq.heappop(self.heap)
        return (name, data)