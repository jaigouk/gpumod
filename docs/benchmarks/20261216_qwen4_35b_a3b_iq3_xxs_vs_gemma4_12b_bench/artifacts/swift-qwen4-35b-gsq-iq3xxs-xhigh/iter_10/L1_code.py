from __future__ import annotations

import threading
from collections import deque
from typing import Callable, Optional


class JobQueue:
    """A basic FIFO job queue."""

    def __init__(self, handler: Optional[Callable[[dict], dict]] = None) -> None:
        self._handler = handler or self._default_handler
        self._pending: deque[str] = deque()
        self._jobs: dict[str, dict] = {}
        self._results: dict[str, dict] = {}
        self._lock = threading.Lock()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job_id: {job_id!r}")
            self._jobs[job_id] = dict(data)
            self._pending.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)

    def process_next(self) -> tuple[str, dict] | None:
        with self._lock:
            if not self._pending:
                return None
            job_id = self._pending.popleft()
        result = self._handler(self._jobs[job_id])
        self._results[job_id] = result
        return job_id, result

    def process_all(self) -> dict[str, dict]:
        while self.process_next() is not None:
            pass
        return dict(self._results)

    def is_pending(self, job_id: str) -> bool:
        return job_id in self._jobs and job_id not in self._results

    def __len__(self) -> int:
        return len(self._pending)

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"status": "completed", "echo": data}


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "cleanup"})
    queue.process_all()
    print(queue.get_result("job1"))