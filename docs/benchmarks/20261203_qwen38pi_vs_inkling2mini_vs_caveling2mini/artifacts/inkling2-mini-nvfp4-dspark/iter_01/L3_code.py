import heapq


class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0

    def add_job(self, name, data, priority=0):
        heapq.heappush(self._heap, (-priority, self._counter, name, data))
        self._counter += 1

    def get_next_job(self):
        if not self._heap:
            return None
        _, _, name, data = heapq.heappop(self._heap)
        return (name, data)