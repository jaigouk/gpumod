import heapq

class JobQueue:
    def __init__(self):
        self._jobs = []
        self._counter = 0

    def add_job(self, name: str, data: dict, priority: int = 0) -> None:
        """
        Adds a job to the queue.
        Higher priority values are processed first.
        Same priority jobs follow FIFO order.
        """
        # We use -priority because heapq is a min-heap, and we want max-priority behavior.
        # We include self._counter to handle the FIFO requirement for equal priorities.
        heapq.heappush(self._jobs, (-priority, self._counter, name, data))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        """
        Returns the highest priority job as (name, data), or None if the queue is empty.
        """
        if not self._jobs:
            return None

        _, _, name, data = heapq.heappop(self._jobs)
        return name, data