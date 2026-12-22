from collections import deque
from typing import Optional


class JobQueue:
    def __init__(self):
        self._queue: deque[tuple[str, dict]] = deque()
        self._jobs: dict[str, dict] = {}
        self._results: dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append((job_id, data))
        self._jobs[job_id] = data
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        return self._results.get(job_id)

    def process_next(self) -> Optional[str]:
        if not self._queue:
            return None
        job_id, data = self._queue.popleft()
        self._results[job_id] = {"job_id": job_id, "data": data, "status": "completed"}
        return job_id

    def process_all(self) -> None:
        while self._queue:
            self.process_next()