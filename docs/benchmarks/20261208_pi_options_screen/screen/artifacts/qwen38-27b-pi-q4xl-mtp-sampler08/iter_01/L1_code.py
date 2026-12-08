from collections import deque
from typing import Optional


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._jobs = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._jobs[job_id] = data
        self._queue.append(job_id)
        return job_id

    def _process_next(self) -> Optional[str]:
        if self._queue:
            job_id = self._queue.popleft()
            data = self._jobs.pop(job_id)
            # Simulate processing by storing the data as the result
            self._results[job_id] = data
            return job_id
        return None

    def get_result(self, job_id: str) -> Optional[dict]:
        if job_id in self._results:
            return self._results[job_id]
        return None