import heapq

class JobQueue:
    def __init__(self):
        self.queue = []
        self.counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0):
        # We use -priority because heapq is a min-heap. 
        # A higher priority number (e.g., 2 for Critical) becomes a smaller 
        # negative number (-2), ensuring it is popped first.
        # The counter ensures FIFO order for jobs with identical priorities.
        heapq.heappush(self.queue, (-priority, self.counter, job_id, data))
        self.counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.queue:
            return None

        _, _, job_id, data = heapq.heappop(self.queue)
        return (job_id, data)