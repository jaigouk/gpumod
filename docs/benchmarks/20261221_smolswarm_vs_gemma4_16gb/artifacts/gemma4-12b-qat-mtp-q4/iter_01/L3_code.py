import heapq

class JobQueue:
    def __init__(self):
        self._queue = []
        self._count = 0

    def add_job(self, job_id: str, job_data: dict, priority: int = 0):
        # Use -priority because heapq is a min-heap and we want higher values first
        # Use self._count to maintain FIFO order for jobs with the same priority
        heapq.heappush(self._queue, (-priority, self._count, job_id, job_data))
        self._count += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._queue:
            return None

        _, _, job_id, job_data = heapq.heappop(self._queue)
        return (job_id, job_data)