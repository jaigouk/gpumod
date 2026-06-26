import heapq
import itertools

class JobQueue:
    def __init__(self):
        self.queue = []
        self.counter = itertools.count()

    def add_job(self, job_id: str, data: dict, priority: int = 0):
        # heapq is a min-heap. To process higher priority numbers (e.g., 2) 
        # before lower ones (e.g., 0), we store priority as a negative value.
        # The counter ensures that jobs with the same priority follow FIFO order.
        heapq.heappush(self.queue, (-priority, next(self.counter), job_id, data))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.queue:
            return None
        _, _, job_id, data = heapq.heappop(self.queue)
        return (job_id, data)