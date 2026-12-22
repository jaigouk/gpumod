from collections import deque
from typing import Dict, Optional


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id not in self._jobs and job_id not in self._results:
            self._queue.append(job_id)
            self._jobs[job_id] = data
        return job_id

    def process_next(self) -> Optional[str]:
        if not self._queue:
            return None
        job_id = self._queue.popleft()
        data = self._jobs.pop(job_id, {})
        self._results[job_id] = {
            "job_id": job_id,
            "data": data,
            "status": "completed",
        }
        return job_id

    def process_all(self) -> None:
        while self._queue:
            self.process_next()

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)