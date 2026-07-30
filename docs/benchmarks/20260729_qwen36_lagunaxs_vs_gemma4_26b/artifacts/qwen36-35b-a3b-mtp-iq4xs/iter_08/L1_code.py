from collections import deque
from typing import Optional

class JobQueue:
    def __init__(self):
        self._queue: deque[dict] = deque()
        self._results: dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append({"job_id": job_id, "data": data})
        return job_id

    def process(self) -> Optional[dict]:
        if not self._queue:
            return None
        job = self._queue.popleft()
        result = {"status": "completed", "data": job["data"]}
        self._results[job["job_id"]] = result
        return result

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id, None)