from collections import deque
from typing import Optional


class JobQueue:
    def __init__(self):
        self._queue: deque = deque()
        self._results: dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append((job_id, data))
        return job_id

    def process_next(self) -> Optional[dict]:
        if not self._queue:
            return None
        job_id, data = self._queue.popleft()
        result = {
            "job_id": job_id,
            "data": data,
            "status": "completed",
        }
        self._results[job_id] = result
        return result

    def process_all(self) -> None:
        while self._queue:
            self.process_next()

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)