import heapq

class JobQueue:
    def __init__(self):
        self._queue = []
        self._counter = 0

    def add_job(self, job_name: str, params: dict, priority: int = 0):
        # heapq is a min-heap. To make higher priority numbers (e.g., 2) 
        # come out first, we store the priority as a negative value.
        # The counter ensures FIFO order for jobs with the same priority.
        heapq.heappush(self._queue, (-priority, self._counter, job_name, params))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._queue:
            return None

        _, _, job_name, params = heapq.heappop(self._queue)
        return (job_name, params)