import heapq

class JobQueue:
    def __init__(self):
        # Use a heap to store jobs. 
        # Elements are stored as tuples: (-priority, sequence_number, job_id, data)
        # - priority is negated because heapq is a min-heap and we want higher values first.
        # - sequence_number ensures FIFO order for jobs with the same priority.
        self.heap = []
        self.sequence_number = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0):
        heapq.heappush(self.heap, (-priority, self.sequence_number, job_id, data))
        self.sequence_number += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.heap:
            return None

        _, _, job_id, data = heapq.heappop(self.heap)
        return (job_id, data)