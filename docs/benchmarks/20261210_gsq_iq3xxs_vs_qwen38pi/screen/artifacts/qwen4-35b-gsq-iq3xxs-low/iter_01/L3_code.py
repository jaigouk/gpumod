import heapq
import itertools


class JobQueue:
    """Priority-based job queue.

    Higher priority jobs are processed first; jobs with equal priority
    are processed in FIFO order.
    """

    PRIORITY_NORMAL = 0
    PRIORITY_HIGH = 1
    PRIORITY_CRITICAL = 2

    def __init__(self):
        self._heap: list[tuple[int, int, int, str, dict]] = []
        self._counter = itertools.count()  # tie-breaker -> FIFO within a priority
        self._jobs: dict[str, dict] = {}   # job_id -> payload

    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> str:
        """Add a job to the queue with the given priority (higher = sooner)."""
        if job_id in self._jobs:
            raise ValueError(f"Duplicate job id: {job_id!r}")
        if not isinstance(priority, int):
            raise TypeError("priority must be an int")

        self._jobs[job_id] = payload
        # Negate priority so max-priority sorts first; counter preserves FIFO.
        heapq.heappush(self._heap, (-priority, next(self._counter), len(self._jobs), job_id, payload))
        return job_id

    def get_next_job(self) -> tuple[str, dict] | None:
        """Return (job_id, payload) of the highest priority job, or None if empty."""
        if not self._heap:
            return None
        _, _, _, job_id, payload = heapq.heappop(self._heap)
        self._jobs.pop(job_id, None)
        return job_id, payload

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Peek at the highest priority job without removing it."""
        if not self._heap:
            return None
        _, _, _, job_id, payload = self._heap[0]
        return job_id, payload

    def remove_job(self, job_id: str) -> bool:
        """Remove a pending job. Returns True if it was found and removed."""
        if job_id not in self._jobs:
            return False
        del self._jobs[job_id]
        self._heap = [entry for entry in self._heap if entry[3] != job_id]
        heapq.heapify(self._heap)
        return True

    def size(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return not self._heap

    def clear(self) -> None:
        self._heap.clear()
        self._jobs.clear()

    def __len__(self) -> int:
        return self.size()

    def __bool__(self) -> bool:
        return not self.is_empty()