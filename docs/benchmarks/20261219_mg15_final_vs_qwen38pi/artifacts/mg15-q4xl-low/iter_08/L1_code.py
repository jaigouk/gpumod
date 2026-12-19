from collections import deque
from typing import Dict, Optional


class JobQueue:
    def __init__(self) -> None:
        self._queue: deque[tuple[str, dict]] = deque()
        self._jobs: Dict[str, dict] = {}
        self._results: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append((job_id, data))
        self._jobs[job_id] = data
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)

    def process_next(self) -> str | None:
        if not self._queue:
            return None
        job_id, data = self._queue.popleft()
        self._results[job_id] = {"job_id": job_id, "data": data, "status": "completed"}
        return job_id

    def process_all(self) -> None:
        while self._queue:
            self.process_next()

    def size(self) -> int:
        return len(self._queue)