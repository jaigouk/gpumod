import heapq
from itertools import count
from typing import Any


class JobQueue:
    """Priority-based job queue.

    Higher priority jobs are processed first; jobs with equal priority keep FIFO order.
    Priority levels: 0 = Normal (default), 1 = High, 2 = Critical.
    """

    NORMAL: int = 0
    HIGH: int = 1
    CRITICAL: int = 2

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._jobs: dict[str, tuple[int, int, dict[str, Any]]] = {}
        self._counter = count()

    # ------------------------------------------------------------------ #
    # Core operations
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, payload: dict[str, Any], priority: int = 0) -> None:
        priority = int(priority)
        seq = next(self._counter)
        self._jobs[job_id] = (priority, seq, payload)
        heapq.heappush(self._heap, (-priority, seq, job_id, payload))

    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Remove and return (job_id, payload) of the highest priority job, else None."""
        while self._heap:
            neg_priority, seq, job_id, payload = heapq.heappop(self._heap)
            entry = self._jobs.get(job_id)
            if entry is None or entry[1] != seq:
                continue  # stale entry (job removed or re-added)
            del self._jobs[job_id]
            return job_id, payload
        return None

    def peek_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Return the next job without removing it."""
        while self._heap:
            neg_priority, seq, job_id, payload = self._heap[0]
            entry = self._jobs.get(job_id)
            if entry is None or entry[1] != seq:
                heapq.heappop(self._heap)
                continue
            return job_id, payload
        return None

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def remove_job(self, job_id: str) -> bool:
        return self._jobs.pop(job_id, None) is not None

    def clear(self) -> None:
        self._heap.clear()
        self._jobs.clear()

    def __len__(self) -> int:
        return len(self._jobs)

    def __bool__(self) -> bool:
        return bool(self._jobs)

    @property
    def is_empty(self) -> bool:
        return not self._jobs

    def __iter__(self):
        """Iterate jobs in processing order without consuming them."""
        live = sorted(self._jobs.items(), key=lambda kv: (-kv[1][0], kv[1][1]))
        for job_id, (_p, _s, payload) in live:
            yield job_id, payload