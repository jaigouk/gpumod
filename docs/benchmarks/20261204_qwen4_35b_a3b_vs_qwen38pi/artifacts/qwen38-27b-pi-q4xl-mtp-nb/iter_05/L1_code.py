import threading
from collections import deque
from typing import Optional


class JobQueue:
    def __init__(self):
        self._queue: deque[tuple[str, dict]] = deque()
        self._results: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._job_ids: set[str] = set()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._job_ids:
                raise ValueError(f"Job ID '{job_id}' already exists")
            self._job_ids.add(job_id)
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            return self._results.get(job_id)

    def process_next(self) -> Optional[tuple[str, dict]]:
        """Process the next job in the queue. Returns (job_id, data) or None if empty."""
        with self._lock:
            if not self._queue:
                return None
            job_id, data = self._queue.popleft()
            return job_id, data

    def _set_result(self, job_id: str, result: dict):
        with self._lock:
            self._results[job_id] = result

    def __len__(self) -> int:
        with self._lock:
            return len(self._queue)

    def is_empty(self) -> bool:
        with self._lock:
            return len(self._queue) == 0