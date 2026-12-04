import threading
from collections import deque
from typing import Callable, Optional


class JobQueue:
    def __init__(self, handler: Optional[Callable[[dict], dict]] = None):
        self._pending: deque = deque()          # FIFO queue of (job_id, data)
        self._results: dict[str, dict] = {}     # job_id -> result
        self._job_ids: set[str] = set()         # for uniqueness check
        self._lock = threading.Lock()
        self._handler = handler or (lambda data: {"status": "completed", "data": data})

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._job_ids:
                raise ValueError(f"Duplicate job_id: {job_id}")
            self._job_ids.add(job_id)
            self._pending.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            return self._results.get(job_id)

    def process_next(self) -> Optional[str]:
        """Process the next job in FIFO order. Returns job_id or None if empty."""
        with self._lock:
            if not self._pending:
                return None
            job_id, data = self._pending.popleft()

        result = self._handler(data)

        with self._lock:
            self._results[job_id] = result
        return job_id

    def process_all(self) -> None:
        while self.process_next() is not None:
            pass