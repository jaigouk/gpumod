import heapq

class JobQueue:
    def __init__(self):
        self._queue = []
        self._index = 0

    def add_job(self, name: str, data: dict, priority: int = 0):
        # heapq is a min-heap. To implement a max-priority queue, 
        # we use -priority. self._index ensures FIFO for same priorities.
        heapq.heappush(self._queue, (-priority, self._index, name, data))
        self._index += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._queue:
            return None

        # Pop the item with the lowest value (-priority, index)
        _, _, name, data = heapq.heappop(self._queue)
        return name, data