import heapq
import itertools
from typing import Any, Dict, List, Optional, Tuple

PRIORITY_NORMAL = 0
PRIORITY_HIGH = 1
PRIORITY_CRITICAL = 2
VALID_PRIORITIES = frozenset({PRIORITY_NORMAL, PRIORITY_HIGH, PRIORITY_CRITICAL})


class JobQueue:
    """Priority-based job queue.

    Higher priority values are processed first; ties are resolved FIFO.
    """

    __slots__ = ("_heap", "_counter", "_size")

    def __init__(self) -> None:
        self._heap: List[Tuple[int, int, str, dict]] = []
        self._counter = itertools.count()
        self._size = 0

    def add_job(self, job_id: str, payload: Dict[str, Any], priority: int = PRIORITY_NORMAL) -> None:
        if not isinstance(priority, int) or isinstance(priority, bool) or priority not in VALID_PRIORITIES:
            raise ValueError(f"priority must be one of {sorted(VALID_PRIORITIES)}, got {priority!r}")
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id, payload))
        self._size += 1

    def get_next_job(self) -> Optional[Tuple[str, Dict[str, Any]]]:
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        self._size -= 1
        return job_id, payload

    def peek_next_job(self) -> Optional[Tuple[str, Dict[str, Any]]]:
        if not self._heap:
            return None
        _, _, job_id, payload = self._heap[0]
        return job_id, payload

    def __len__(self) -> int:
        return self._size

    @property
    def is_empty(self) -> bool:
        return not self._heap

    def clear(self) -> None:
        self._heap.clear()
        self._size = 0

    def __repr__(self) -> str:
        return f"JobQueue(size={self._size})"