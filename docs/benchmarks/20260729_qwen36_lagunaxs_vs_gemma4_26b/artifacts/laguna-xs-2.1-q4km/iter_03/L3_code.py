import heapq

class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0

    def add_job(self, name, job, priority=0):
        entry = (-priority, self._counter, name, job)
        heapq.heappush(self._heap, entry)
        self._counter += 1

    def get_next_job(self):
        if not self._heap:
            return None
        _, _, name, job = heapq.heappop(self._heap)
        return (name, job)