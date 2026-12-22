import heapq
from itertools import count
from typing import Any, Dict, Optional, Tuple


class JobQueue:
    def __init__(self) -> None:
        self._heap: list[Tuple[int, int, str, Dict[str, Any]]] = []
        self._counter = count()

    def add_job(self, job_id: str, payload: Dict[str, Any], priority: int = 0) -> None:
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id, payload))

    def get_next_job(self) -> Tuple[str, Dict[str, Any]] | None:
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        return (job_id, payload)

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)