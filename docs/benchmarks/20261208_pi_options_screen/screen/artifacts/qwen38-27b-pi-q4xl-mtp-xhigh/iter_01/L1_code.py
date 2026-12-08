from __future__ import annotations

from collections import deque


class JobQueue:
    def __init__(self) -> None:
        self._queue = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append((job_id, data))
        return job_id

    def process_next(self) -> str | None:
        if not self._queue:
            return None

        job_id, data = self._queue.popleft()
        self._results[job_id] = {"status": "completed", "data": data}
        return job_id

    def process_all(self) -> None:
        while self.process_next() is not None:
            pass

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)