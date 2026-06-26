from collections import deque
from typing import Optional


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._counter = 0

    def add_job(self, job_id: str, data: dict) -> str:
        self._counter += 1
        self._queue.append((self._counter, job_id, data))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        return self._results.get(job_id)

    def process_jobs(self):
        while self._queue:
            counter, job_id, data = self._queue.popleft()
            result = self._execute(data)
            self._results[job_id] = result

    def _execute(self, data: dict) -> dict:
        return {"status": "completed", "data": data}