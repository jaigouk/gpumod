import heapq

class JobQueue:
    def __init__(self):
        self._queue = []
        self._counter = 0

    def add_job(self, job_name: str, job_data: dict, priority: int = 0):
        # Use negative priority because heapq is a min-heap, 
        # but we want higher numbers to be processed first.
        # The counter ensures FIFO order for jobs with the same priority.
        heapq.heappush(self._queue, (-priority, self._counter, job_name, job_data))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._queue:
            return None

        priority_neg, count, job_name, job_data = heapq.heappop(self._queue)
        return (job_name, job_data)