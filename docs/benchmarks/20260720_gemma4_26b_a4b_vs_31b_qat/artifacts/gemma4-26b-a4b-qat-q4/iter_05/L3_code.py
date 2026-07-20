import heapq

class JobQueue:
    def __init__(self):
        self._heap = []
        self._count = 0

    def add_job(self, name: str, data: dict, priority: int = 0) -> None:
        # We use -priority because heapq is a min-heap, but we want a max-priority queue.
        # We use self._count as a tie-breaker to ensure FIFO order for jobs with same priority.
        heapq.heappush(self._heap, (-priority, self._count, name, data))
        self._count += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None

        _, _, name, data = heapq.heappop(self._heap)
        return name, data