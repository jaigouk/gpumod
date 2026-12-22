import heapq

class JobQueue:
    def __init__(self):
        self.queue = []
        self.entry_count = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0):
        # Python's heapq is a min-heap. 
        # To make higher priority numbers come first, we use negative priority.
        # The entry_count ensures FIFO order for jobs with the same priority.
        heapq.heappush(self.queue, (-priority, self.entry_count, job_id, data))
        self.entry_count += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.queue:
            return None

        priority, count, job_id, data = heapq.heappop(self.queue)
        return (job_id, data)