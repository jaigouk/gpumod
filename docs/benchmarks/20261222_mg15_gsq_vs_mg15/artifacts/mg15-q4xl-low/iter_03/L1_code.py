from collections import deque
from typing import Optional


class JobQueue:
    def __init__(self):
        self._queue: deque = deque()
        self._jobs: dict = {}
        self._results: dict = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append(job_id)
        self._jobs[job_id] = data
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)

    def process_next(self) -> str | None:
        if not self._queue:
            return None
        job_id = self._queue.popleft()
        data = self._jobs.pop(job_id, {})
        self._results[job_id] = {
            "job_id": job_id,
            "status": "completed",
            "data": data,
        }
        return job_id

    def process_all(self) -> None:
        while self._queue:
            self.process_next()

    def __len__(self) -> int:
        return len(self._queue)