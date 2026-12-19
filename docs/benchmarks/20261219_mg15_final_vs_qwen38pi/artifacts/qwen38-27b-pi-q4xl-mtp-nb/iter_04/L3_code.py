import heapq


class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0

    def add_job(self, name: str, data: dict, priority: int = 0) -> None:
        # Higher priority should be processed first.
        # We use negative priority so that higher priority (larger number) comes first in min-heap.
        # For same priority, FIFO order is maintained by the counter.
        entry = (-priority, self._counter, name, data)
        heapq.heappush(self._heap, entry)
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        neg_priority, counter, name, data = heapq.heappop(self._heap)
        return (name, data)

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return len(self._heap) > 0