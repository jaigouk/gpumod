from collections import deque
from typing import Optional


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append((job_id, data))
        self._process_queue()
        return job_id

    def _process_queue(self):
        while self._queue:
            job_id, data = self._queue.popleft()
            self._results[job_id] = {
                "job_id": job_id,
                "data": data,
                "status": "completed",
            }

    def process_next(self):
        if not self._queue:
            return None
        job_id, data = self._queue.popleft()
        self._results[job_id] = {
            "job_id": job_id,
            "data": data,
            "status": "completed",
        }
        return job_id

    def process_all(self):
        self._process_queue()

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)