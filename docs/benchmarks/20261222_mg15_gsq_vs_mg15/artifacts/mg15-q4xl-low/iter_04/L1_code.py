from collections import deque
from typing import Dict, Optional


class JobQueue:
    def __init__(self):
        self._queue: deque = deque()
        self._jobs: Dict[str, dict] = {}
        self._results: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id not in self._jobs:
            self._jobs[job_id] = data
            self._queue.append(job_id)
        self._process_queue()
        return job_id

    def _process_queue(self) -> None:
        while self._queue:
            job_id = self._queue.popleft()
            data = self._jobs.pop(job_id, {})
            self._results[job_id] = {
                "job_id": job_id,
                "data": data,
                "status": "completed",
            }

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)