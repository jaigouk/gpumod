from collections import deque
from typing import Optional


class JobQueue:
    def __init__(self):
        self._queue: deque[str] = deque()
        self._jobs: dict[str, dict] = {}
        self._results: dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._jobs[job_id] = data
        self._queue.append(job_id)
        return job_id

    def process_next(self) -> Optional[str]:
        if not self._queue:
            return None
        job_id = self._queue.popleft()
        data = self._jobs.pop(job_id, {})
        self._results[job_id] = {"job_id": job_id, "status": "completed", "data": data}
        return job_id

    def process_all(self) -> None:
        while self._queue:
            self.process_next()

    def get_result(self, job_id: str) -> dict | None:
        result = self._results.get(job_id)
        return dict(result) if result is not None else None