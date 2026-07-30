from collections import deque
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        self._queue: deque = deque()
        self._results: Dict[str, Optional[dict]] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append({"job_id": job_id, "data": data})
        self._results[job_id] = None
        return job_id

    def process(self) -> Optional[str]:
        if not self._queue:
            return None
        job = self._queue.popleft()
        job_id = job["job_id"]
        self._results[job_id] = {"status": "completed", "data": job["data"]}
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)