from __future__ import annotations

import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, dict(data)))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        self._process_until(job_id)
        with self._lock:
            result = self._results.get(job_id)
            if result is None:
                return None
            return dict(result)

    def process(self):
        with self._lock:
            while self._queue:
                job_id, data = self._queue.popleft()
                self._results[job_id] = dict(data)

    def _process_until(self, job_id: str):
        with self._lock:
            if job_id in self._results:
                return

            found = False
            for queued_id, _ in self._queue:
                if queued_id == job_id:
                    found = True
                    break

            if not found:
                return

            while self._queue:
                current_id, data = self._queue.popleft()
                self._results[current_id] = dict(data)
                if current_id == job_id:
                    break