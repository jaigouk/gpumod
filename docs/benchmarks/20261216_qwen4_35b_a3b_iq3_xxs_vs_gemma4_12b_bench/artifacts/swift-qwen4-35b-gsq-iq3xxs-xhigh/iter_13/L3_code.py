from __future__ import annotations

import heapq
from itertools import count
from typing import Any

# Priority levels (higher value == processed sooner)
NORMAL = 0
HIGH = 1
CRITICAL = 2


class JobQueue:
    """Priority-based job queue.

    Jobs are popped highest-priority first; jobs sharing a priority keep FIFO order.
    """

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, dict[str, Any]]] = []
        self._seq = count()
        self._size = 0

    def add_job(self, job_id: str, data: dict[str, Any], priority: int = NORMAL) -> None:
        """Enqueue a job. priority: 0=normal, 1=high, 2=critical."""
        heapq.heappush(self._heap, (-int(priority), next(self._seq), job_id, data))
        self._size += 1

    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        """Remove and return the (job_id, data) of the highest-priority job."""
        if not self._heap:
            return None
        self._size -= 1
        _, _, job_id, data = heapq.heappop(self._heap)
        return job_id, data

    def peek(self) -> tuple[str, dict[str, Any]] | None:
        """Highest-priority job without removing it."""
        if not self._heap:
            return None
        return self._heap[0][2], self._heap[0][3]

    def remove_job(self, job_id: str) -> bool:
        """Remove a specific job. Returns True if found."""
        for i, (_, _, jid, _) in enumerate(self._heap):
            if jid == job_id:
                heapq.heappop(self._heap) if i == 0 else _lazy_delete(self._heap, i)
                self._size -= 1
                return True
        return False

    def __len__(self) -> int:
        return self._size

    @property
    def is_empty(self) -> bool:
        return self._size == 0

    def __iter__(self):
        for _, _, job_id, data in sorted(self._heap):
            yield job_id, data

    def __repr__(self) -> str:
        return f"JobQueue(size={self._size})"


def _lazy_delete(heap: list, index: int) -> None:
    """Pop an arbitrary index from a heap in O(n) (rare operation)."""
    item = heap.pop(index)
    if index < len(heap):
        heap.append(item)
        while index > 0:
            parent = (index - 1) // 2
            if heap[index] < heap[parent]:
                heap[index], heap[parent] = heap[parent], heap[index]
                index = parent
            else:
                break
        while True:
            left, right = 2 * index + 1, 2 * index + 2
            smallest = index
            for child in (left, right):
                if child < len(heap) and heap[child] < heap[smallest]:
                    smallest = child
            if smallest == index:
                break
            heap[index], heap[smallest] = heap[smallest], heap[index]
            index = smallest