from __future__ import annotations

import heapq
import itertools
from typing import Any, Dict, Optional, Tuple


class JobQueue:
    """Priority-based job queue.

    Priority levels:
        0 -> Normal (default)
        1 -> High
        2 -> Critical

    Higher priority jobs are processed first; jobs with equal priority
    keep their original FIFO order.
    """

    NORMAL: int = 0
    HIGH: int = 1
    CRITICAL: int = 2
    VALID_PRIORITIES: Tuple[int, ...] = (0, 1, 2)

    def __init__(self) -> None:
        # (negative priority, insertion sequence, name, payload)
        self._heap: list[tuple[int, int, str, Dict[str, Any]]] = []
        self._counter = itertools.count()
        self._size: int = 0

    # ------------------------------------------------------------------ #
    # Core API
    # ------------------------------------------------------------------ #
    def add_job(
        self,
        name: str,
        payload: Optional[Dict[str, Any]] = None,
        priority: int = 0,
    ) -> None:
        """Add a job with an optional priority (default 0 = Normal)."""
        if not isinstance(name, str):
            raise TypeError("job name must be a string")
        if payload is None:
            payload = {}
        if not isinstance(payload, dict):
            raise TypeError("job payload must be a dict")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError("priority must be an integer")
        if priority not in self.VALID_PRIORITIES:
            raise ValueError(
                f"invalid priority {priority!r}; expected one of {self.VALID_PRIORITIES}"
            )

        heapq.heappush(
            self._heap,
            (-priority, next(self._counter), name, payload),
        )
        self._size += 1

    def get_next_job(self) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Remove and return the highest priority job as (name, payload).

        Returns None when the queue is empty.
        """
        if not self._heap:
            return None
        _, _, name, payload = heapq.heappop(self._heap)
        self._size -= 1
        return name, payload

    def peek_next_job(self) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Return the highest priority job without removing it."""
        if not self._heap:
            return None
        _, _, name, payload = self._heap[0]
        return name, payload

    def run_next(self, handler) -> Optional[bool]:
        """Pop the next job and pass it to `handler(name, payload)`."""
        job = self.get_next_job()
        if job is None:
            return None
        handler(*job)
        return True

    def run_all(self, handler) -> int:
        """Process every job (highest priority first). Returns count run."""
        count = 0
        while self.get_next_job() is not None:
            handler(*self._pop_raw())
            count += 1
        return count

    # ------------------------------------------------------------------ #
    # Helpers / introspection
    # ------------------------------------------------------------------ #
    def _pop_raw(self) -> Tuple[str, Dict[str, Any]]:
        _, _, name, payload = heapq.heappop(self._heap)
        return name, payload

    def jobs(self) -> list[tuple[int, str, Dict[str, Any]]]:
        """All pending jobs ordered by processing order: (priority, name, payload)."""
        return [
            (-neg_priority, name, payload)
            for neg_priority, _seq, name, payload in sorted(self._heap)
        ]

    def remove_job(self, name: str) -> bool:
        """Remove the first pending job with the given name. Returns success."""
        for index, (_neg, _seq, job_name, _payload) in enumerate(self._heap):
            if job_name == name:
                heapq.heappop(self._heap)
                # re-push everything else (heap invariant preserved by rebuild)
                removed = self._heap.pop(index) if index < len(self._heap) else None
                del removed
                # simple rebuild to keep heap valid
                self._heap = [
                    item for item in self._heap if item is not removed
                ] if removed is not None else self._heap
                heapq.heapify(self._heap)
                self._size -= 1
                return True
        return False

    def clear(self) -> None:
        self._heap.clear()
        self._size = 0

    def is_empty(self) -> bool:
        return self._size == 0

    def __len__(self) -> int:
        return self._size

    def __bool__(self) -> bool:
        return self._size > 0

    def __iter__(self):
        return iter(self.jobs())

    def __repr__(self) -> str:
        return f"JobQueue(size={self._size}, jobs={self.jobs()})"