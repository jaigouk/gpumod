import heapq
import itertools
from typing import Any, Optional


class JobQueue:
    """Priority-based job queue.

    Priority levels: 0 = normal, 1 = high, 2 = critical.
    Higher priority is processed first; ties are resolved FIFO.
    """

    PRIORITIES = {"normal": 0, "high": 1, "critical": 2}

    def __init__(self, max_priority: Optional[int] = 2):
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()
        self._max_priority = max_priority

    def add_job(self, job_id: str, data: dict[str, Any], priority: int = 0) -> None:
        if not isinstance(priority, int):
            raise TypeError("priority must be an int")
        if self._max_priority is not None and priority > self._max_priority:
            raise ValueError(f"priority {priority} exceeds max {self._max_priority}")

        # Negate priority so heapq (min-heap) pops the highest priority first;
        # _counter keeps FIFO order for equal priorities.
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id, data))

    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        if not self._heap:
            return None
        _, _, job_id, data = heapq.heappop(self._heap)
        return job_id, data

    def peek(self) -> tuple[str, dict[str, Any]] | None:
        if not self._heap:
            return None
        _, _, job_id, data = self._heap[0]
        return job_id, data

    def __len__(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return not self._heap

    def run_all(self) -> list[tuple[str, dict[str, Any]]]:
        results: list[tuple[str, dict[str, Any]]] = []
        while (job := self.get_next_job()) is not None:
            results.append(job)
        return results


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    print(queue.run_all())  # critical, high, normal