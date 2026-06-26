import threading
from collections import deque
from typing import Optional


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results: dict[str, dict] = {}
        self._lock = threading.Lock()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            return self._results.get(job_id)