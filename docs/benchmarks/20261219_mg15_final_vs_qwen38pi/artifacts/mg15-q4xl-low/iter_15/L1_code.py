from collections import deque
from typing import Dict, Optional


class JobQueue:
    def __init__(self) -> None:
        self._queue: deque = deque()
        self._jobs: Dict[str, dict] = {}
        self._results: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append(job_id)
        self._jobs[job_id] = data
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        return self._results.get(job_id)

    def process_next(self) -> Optional[str]:
        if not self._queue:
            return None
        job_id = self._queue.popleft()
        data = self._jobs.pop(job_id, None)
        if data is not None:
            self._results[job_id] = dict(data)
        return job_id

    def process_all(self) -> None:
        while self._queue:
            self.process_next()