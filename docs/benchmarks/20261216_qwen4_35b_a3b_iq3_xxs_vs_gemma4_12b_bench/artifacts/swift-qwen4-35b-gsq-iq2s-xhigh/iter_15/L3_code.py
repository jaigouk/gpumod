import heapq
from itertools import count
from typing import Optional


class JobQueue:
    """Priority job queue: higher priority first, FIFO within the same priority."""

    PRIORITIES = {"normal": 0, "high": 1, "critical": 2}
    LEVELS = (0, 1, 2)

    def __init__(self, validate_priority: bool = True):
        self._heap: list[tuple[int, int, str, dict]] = []
        self._seq = count()
        self._validate = validate_priority

    def add_job(self, job_id: str, payload: Optional[dict] = None, priority: int = 0) -> None:
        if self._validate and priority not in self.LEVELS:
            raise ValueError(f"priority must be one of {self.LEVELS}")
        # Unique sequence number guarantees FIFO order among equal priorities.
        heapq.heappush(self._heap, (-priority, next(self._seq), job_id, dict(payload or {})))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        return job_id, payload

    def peek(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        return job_id, payload

    def drain(self) -> list[tuple[str, dict]]:
        jobs = []
        while self._heap:
            jobs.append(self.get_next_job())
        return jobs

    def clear(self) -> None:
        self._heap.clear()

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __repr__(self) -> str:
        return f"JobQueue(size={len(self._heap)})"