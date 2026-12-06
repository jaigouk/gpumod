import heapq
import itertools
from typing import Any


class JobQueue:
    def __init__(self) -> None:
        self._heap: list[tuple[int, int, int, str, dict]] = []
        self._counter = itertools.count()
        self._jobs: dict[str, tuple[int, int, str, dict]] = {}

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Add a job with the given priority. Higher priority runs first;
        equal priorities keep insertion (FIFO) order."""
        if job_id in self._jobs:
            raise ValueError(f"Duplicate job id: {job_id}")
        if priority not in (0, 1, 2):
            raise ValueError(f"Invalid priority {priority}; use 0, 1, or 2")

        seq = next(self._counter)
        heapq.heappush(self._heap, (-priority, seq, seq, job_id, data))
        self._jobs[job_id] = (priority, seq, job_id, data)

    def get_next_job(self) -> tuple[str, dict] | None:
        """Return (job_id, data) of the highest priority job, or None."""
        while self._heap:
            neg_priority, _, seq, job_id, data = heapq.heappop(self._heap)
            self._jobs.pop(job_id, None)
            return job_id, data
        return None

    def peek_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, _, job_id, data = self._heap[0]
        return job_id, data

    def remove_job(self, job_id: str) -> bool:
        if job_id not in self._jobs:
            return False
        priority, _, _, data = self._jobs.pop(job_id)
        self._heap = [
            item for item in self._heap if item[3] != job_id
        ]
        heapq.heapify(self._heap)
        return True

    def __len__(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return not self._heap

    def jobs_by_priority(self) -> dict[int, list[str]]:
        result: dict[int, list[str]] = {0: [], 1: [], 2: []}
        for neg_priority, _, _, job_id, _ in sorted(self._heap):
            result[-neg_priority].append(job_id)
        return result

    def process_all(self, handler=None):
        results = []
        while self._heap:
            job = self.get_next_job()
            if job is None:
                break
            job_id, data = job
            results.append(handler(job_id, data) if handler else (job_id, data))
        return results