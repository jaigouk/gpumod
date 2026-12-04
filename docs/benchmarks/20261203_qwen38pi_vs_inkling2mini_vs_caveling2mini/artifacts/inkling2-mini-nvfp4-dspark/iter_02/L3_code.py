import heapq
from typing import Any


class JobQueue:
    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = 0

    def add_job(self, job_name: str, metadata: dict[str, Any], priority: int = 0) -> None:
        heapq.heappush(self._heap, (-priority, self._counter, job_name, metadata))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, job_name, metadata = heapq.heappop(self._heap)
        return job_name, metadata