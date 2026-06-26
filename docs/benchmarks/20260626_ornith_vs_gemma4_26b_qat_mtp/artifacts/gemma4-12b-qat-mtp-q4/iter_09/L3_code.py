import heapq

class JobQueue:
    def __init__(self):
        # Use a list for the heap
        self.queue = []
        # Counter to maintain FIFO order for jobs with the same priority
        self.counter = 0

    def add_job(self, name: str, details: dict, priority: int = 0):
        """
        Adds a job to the queue with a given priority.
        Higher priority numbers are processed first.
        """
        # Python's heapq is a min-heap. To process higher priority numbers first, 
        # we store the priority as a negative value.
        # The counter ensures that if priorities are equal, the earlier job is popped first.
        heapq.heappush(self.queue, (-priority, self.counter, name, details))
        self.counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        """
        Retrieves and removes the highest priority job from the queue.
        Returns a tuple of (name, details) or None if the queue is empty.
        """
        if not self.queue:
            return None

        priority_neg, count, name, details = heapq.heappop(self.queue)
        return (name, details)