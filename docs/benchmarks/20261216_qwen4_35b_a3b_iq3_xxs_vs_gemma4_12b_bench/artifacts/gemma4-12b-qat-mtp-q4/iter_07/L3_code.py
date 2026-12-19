import heapq

class JobQueue:
    def __init__(self):
        self.queue = []
        self.counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0):
        # Python's heapq is a min-heap. To simulate a max-priority queue,
        # we use the negative of the priority.
        # The self.counter ensures FIFO order for jobs with the same priority.
        heapq.heappush(self.queue, (-priority, self.counter, job_id, data))
        self.counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.queue:
            return None

        priority_neg, count, job_id, data = heapq.heappop(self.queue)
        return (job_id, data)