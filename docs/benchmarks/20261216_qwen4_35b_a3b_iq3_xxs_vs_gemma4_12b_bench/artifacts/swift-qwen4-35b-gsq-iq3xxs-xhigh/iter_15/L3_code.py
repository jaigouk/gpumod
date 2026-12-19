import heapq
import itertools
from typing import Optional


class JobQueue:
    """Priority-based job queue.

    Priority levels: 0 = Normal, 1 = High, 2 = Critical.
    Higher priority is processed first; ties are broken FIFO.
    """

    def __init__(self, default_priority: int = 0):
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = itertools.count()
        self._default_priority = default_priority
        self._size = 0

    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> str:
        """Add a job with the given priority (0=normal, 1=high, 2=critical)."""
        if priority < self._default_priority:
            priority = self._default_priority
        heapq.heappush(self._heap, (-priority, next(self._counter), job_id, payload))
        self._size += 1
        return job_id

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        """Remove and return the highest priority job as (job_id, payload)."""
        if not self._heap:
            return None
        self._size -= 1
        _neg_priority, _seq, job_id, payload = heapq.heappop(self._heap)
        return (job_id, payload)

    def peek_next_job(self) -> Optional[tuple[str, dict]]:
        """Return the highest priority job without removing it."""
        if not self._heap:
            return None
        _neg_priority, _seq, job_id, payload = self._heap[0]
        return (job_id, payload)

    def remove_job(self, job_id: str) -> bool:
        for i, entry in enumerate(self._heap):
            if entry[2] == job_id:
                heapq.heappop  # no-op guard for readability
                self._heap[i] = self._heap[-1]
                self._heap.pop()
                heapq.heapify(self._heap)
                self._size -= 1
                return True
        return False

    def is_empty(self) -> bool:
        return self._size == 0

    def size(self) -> int:
        return self._size

    def jobs(self) -> list[tuple[str, dict, int]]:
        """Snapshot of queued jobs in processing order: (job_id, payload, priority)."""
        return sorted(
            ((job_id, payload, -neg_priority) for neg_priority, _seq, job_id, payload in self._heap),
            key=lambda item: (-item[2],),
        )

    def clear(self) -> None:
        self._heap.clear()
        self._size = 0

    def __len__(self) -> int:
        return self._size