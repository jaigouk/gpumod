import heapq

class JobQueue:
    def __init__(self):
        self._heap = []
        self._insertion_counter = 0

    def add_job(self, name: str, job_dict: dict, priority: int = 0) -> None:
        entry = (-priority, self._insertion_counter, name, job_dict)
        heapq.heappush(self._heap, entry)
        self._insertion_counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        entry = heapq.heappop(self._heap)
        return (entry[2], entry[3])