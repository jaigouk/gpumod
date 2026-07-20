import heapq

class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0

    def add_job(self, name: str, metadata: dict, priority: int = 0):
        # Use -priority because heapq is a min-heap (higher priority number should be "smaller")
        # Use self._counter to ensure FIFO order for jobs with the same priority
        heapq.heappush(self._heap, (-priority, self._counter, name, metadata))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None

        _, _, name, metadata = heapq.heappop(self._heap)
        return (name, metadata)