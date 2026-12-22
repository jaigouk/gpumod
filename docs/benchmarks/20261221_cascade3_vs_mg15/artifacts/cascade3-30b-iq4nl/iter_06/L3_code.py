import heapq

class JobQueue:
    def __init__(self):
        self._heap = []
        self._seq = 0

    def add_job(self, job_name: str, data: dict, priority: int = 0) -> None:
        heapq.heappush(self._heap, (-priority, self._seq, job_name, data))
        self._seq += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, job_name, data = heapq.heappop(self._heap)
        return job_name, data