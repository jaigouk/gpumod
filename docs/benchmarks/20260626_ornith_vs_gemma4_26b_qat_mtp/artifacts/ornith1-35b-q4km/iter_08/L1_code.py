from __future__ import annotations
import collections

class JobQueue:
    def __init__(self):
        self._queue = collections.deque()
        self._results = {}
        self._job_data = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._results or job_id in self._job_data:
            raise ValueError(f"Job ID '{job_id}' already exists.")
        self._queue.append(job_id)
        self._job_data[job_id] = data
        return job_id

    def process_next(self):
        """Process the next job in FIFO order."""
        if not self._queue:
            return None
        job_id = self._queue.popleft()
        data = self._job_data.pop(job_id)
        # Simulate job processing
        result = {"status": "completed", "data": data}
        self._results[job_id] = result
        return result

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)