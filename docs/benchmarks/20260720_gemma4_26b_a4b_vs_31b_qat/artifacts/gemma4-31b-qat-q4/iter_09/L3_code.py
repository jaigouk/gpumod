import heapq

class JobQueue:
    def __init__(self):
        self._jobs = []
        self._count = 0

    def add_job(self, name: str, data: dict, priority: int = 0):
        # Use -priority because heapq is a min-heap, and we want higher numbers first.
        # self._count ensures FIFO order for jobs with the same priority.
        heapq.heappush(self._jobs, (-priority, self._count, name, data))
        self._count += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None

        priority, count, name, data = heapq.heappop(self._jobs)
        return name, data