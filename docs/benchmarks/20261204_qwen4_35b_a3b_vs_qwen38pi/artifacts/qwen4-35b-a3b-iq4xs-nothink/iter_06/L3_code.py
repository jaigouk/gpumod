from __future__ import annotations

import itertools
import threading
from typing import Any


class JobQueue:
    """Priority-based job scheduling queue.

    Higher priority jobs are processed before lower priority ones.
    Jobs with the same priority maintain FIFO (insertion) order.

    Priority levels:
        0 -> Normal (default)
        1 -> High
        2 -> Critical
    """

    def __init__(self) -> None:
        self._jobs: list[tuple[int, int, str, dict[str, Any]]] = []
        self._counter = itertools.count()
        self._lock = threading.Lock()

    def add_job(self, job_id: str, data: dict[str, Any], priority: int = 0) -> None:
        """Add a job with the given priority. Higher priority runs first."""
        if not isinstance(priority, int):
            raise TypeError("priority must be an integer")
        with self._lock:
            seq = next(self._counter)
            # Sort key: larger priority first (-priority), then FIFO (seq).
            self._jobs.append((priority, seq, job_id, data))

    def get_next_job(self) -> tuple[str, dict] | None:
        """Return the highest-priority job as (job_id, data), or None if empty."""
        with self._lock:
            if not self._jobs:
                return None
            # Find entry with max priority; ties broken by smallest seq (FIFO).
            best_idx = 0
            best_priority = self._jobs[0][0]
            best_seq = self._jobs[0][1]
            for i in range(1, len(self._jobs)):
                prio, seq = self._jobs[i][0], self._jobs[i][1]
                if (prio > best_priority) or (prio == best_priority and seq < best_seq):
                    best_idx = i
                    best_priority = prio
                    best_seq = seq
            _, _, job_id, data = self._jobs.pop(best_idx)
            return job_id, data

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def is_empty(self) -> bool:
        with self._lock:
            return not self._jobs


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)

    print(queue.get_next_job())  # ('critical', {'type': 'critical'})
    print(queue.get_next_job())  # ('high', {'type': 'high'})
    print(queue.get_next_job())  # ('normal', {'type': 'normal'})
    print(queue.get_next_job())  # None