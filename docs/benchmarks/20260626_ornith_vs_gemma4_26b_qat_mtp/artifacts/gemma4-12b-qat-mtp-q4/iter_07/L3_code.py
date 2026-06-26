import heapq

class JobQueue:
    def __init__(self):
        self.heap = []
        self.counter = 0

    def add_job(self, job_id: str, details: dict, priority: int = 0):
        # heapq is a min-heap. To treat higher integers as higher priority, 
        # we negate the priority.
        # We include self.counter to ensure FIFO order for jobs with the same priority.
        heapq.heappush(self.heap, (-priority, self.counter, job_id, details))
        self.counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.heap:
            return None

        # Pop the smallest value (which is the highest negated priority)
        _, _, job_id, details = heapq.heappop(self.heap)
        return (job_id, details)