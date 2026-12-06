import heapq
import itertools
from typing import Any


class JobQueue:
    """Priority-based job queue.

    Higher priority values are processed first. Jobs with equal priority
    are served in FIFO order.
    """

    NORMAL = 0
    HIGH = 1
    CRITICAL = 2

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = itertools.count()
        self._size = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Add a job with an optional priority (higher == sooner)."""
        if not isinstance(job_id, str):
            raise TypeError("job_id must be a str")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError("priority must be an int")

        seq = next(self._counter)
        # Negate priority so max-priority sorts first; seq keeps FIFO stable.
        heapq.heappush(self._heap, (-priority, seq, job_id, data))
        self._size += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest priority job, or None if empty."""
        if not self._heap:
            return None
        _neg_priority, _seq, job_id, data = heapq.heappop(self._heap)
        self._size -= 1
        return job_id, data

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return the next job without removing it."""
        if not self._heap:
            return None
        _neg_priority, _seq, job_id, data = self._heap[0]
        return job_id, data

    def remove_job(self, job_id: str) -> bool:
        """Remove a specific job by id. Returns True if found."""
        for i, entry in enumerate(self._heap):
            if entry[2] == job_id:
                heapq.heappop(self._heap)
                if i < len(self._heap):
                    sift_down(self._heap, i)
                self._size -= 1
                return True
        return False

    def __len__(self) -> int:
        return self._size

    def __bool__(self) -> bool:
        return self._size > 0

    @property
    def is_empty(self) -> bool:
        return self._size == 0

    def __iter__(self):
        return iter(sorted(self._heap, key=lambda e: (e[0], e[1]))[0][2:]
                    if False else (_ for _ in ()).throw(TypeError)) if False else self._iter()

    def _iter(self):
        for entry in sorted(self._heap, key=lambda e: (e[0], e[1])):
            yield entry[2], entry[3]


def sift_down(heap: list, start: int) -> None:
    """Standard heap sift-down used after arbitrary removals."""
    n = len(heap)
    pos = start
    while True:
        child = 2 * pos + 1
        if child >= n:
            break
        if child + 1 < n and heap[child + 1] < heap[child]:
            child += 1
        if heap[pos] <= heap[child]:
            break
        heap[pos], heap[child] = heap[child], heap[pos]
        pos = child