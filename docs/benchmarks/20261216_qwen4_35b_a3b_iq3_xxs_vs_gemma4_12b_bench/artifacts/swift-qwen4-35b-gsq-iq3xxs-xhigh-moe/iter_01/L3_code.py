import heapq
from itertools import count
from typing import Any, Optional


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0 -> Normal (default)
        1 -> High
        2 -> Critical
    Higher priority jobs are processed first; jobs with equal priority
    preserve FIFO (insertion) order.
    """

    MIN_PRIORITY = 0
    MAX_PRIORITY = 2

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict]] = []  # (-priority, seq, job_id, data)
        self._counter = count()
        self._size = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if not isinstance(priority, int):
            raise TypeError("priority must be an int")
        if priority < self.MIN_PRIORITY or priority > self.MAX_PRIORITY:
            raise ValueError(
                f"priority must be between {self.MIN_PRIORITY} and {self.MAX_PRIORITY}"
            )
        seq = next(self._counter)
        heapq.heappush(self._heap, (-priority, seq, job_id, data))
        self._size += 1

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        """Remove and return the highest priority job as (job_id, data)."""
        if not self._heap:
            return None
        self._size -= 1
        _, _, job_id, data = heapq.heappop(self._heap)
        return job_id, data

    # -- helpers -------------------------------------------------------------

    def peek_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._heap:
            return None
        _, _, job_id, data = self._heap[0]
        return job_id, data

    def remove_job(self, job_id: str) -> bool:
        for i, (_, _, jid, _) in enumerate(self._heap):
            if jid == job_id:
                heapq.heappop(self._heap)
                self._size -= 1
                # lazy rebuild keeps heap invariant
                heapq.heapify(self._heap)
                return True
        return False

    def __len__(self) -> int:
        return self._size

    def is_empty(self) -> bool:
        return self._size == 0

    def __repr__(self) -> str:
        return f"JobQueue(size={self._size})"


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)
    queue.add_job("normal2", {"type": "normal"}, priority=0)

    order = []
    while not queue.is_empty():
        order.append(queue.get_next_job())

    print(order)  # [('critical', ...), ('high', ...), ('normal', ...), ('normal2', ...)]