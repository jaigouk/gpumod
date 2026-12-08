from __future__ import annotations

import threading
from collections import deque


class JobQueue:
    def __init__(self) -> None:
        self._queue: deque[str] = deque()
        self._jobs: dict[str, dict] = {}
        self._results: dict[str, dict] = {}
        self._lock = threading.Lock()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._results.pop(job_id, None)
            if job_id not in self._queue:
                self._queue.append(job_id)
            self._jobs[job_id] = data.copy()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            if job_id in self._results:
                return self._results[job_id].copy()

            if job_id not in self._jobs:
                return None

            while self._queue:
                current_id = self._queue.popleft()
                data = self._jobs.pop(current_id, {})
                self._results[current_id] = data.copy()
                if current_id == job_id:
                    break

            result = self._results.get(job_id)
            return result.copy() if result is not None else None