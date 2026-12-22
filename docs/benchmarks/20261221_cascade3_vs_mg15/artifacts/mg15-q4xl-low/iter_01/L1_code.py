from collections import deque
from typing import Dict, Optional


class JobQueue:
    def __init__(self):
        self._queue: deque = deque()
        self._jobs: Dict[str, dict] = {}
        self._results: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._jobs[job_id] = data
        self._queue.append((job_id, data))
        self._process()
        return job_id

    def _process(self) -> None:
        while self._queue:
            job_id, data = self._queue.popleft()
            self._results[job_id] = {
                "job_id": job_id,
                "status": "completed",
                "data": data,
                "result": data,
            }

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)