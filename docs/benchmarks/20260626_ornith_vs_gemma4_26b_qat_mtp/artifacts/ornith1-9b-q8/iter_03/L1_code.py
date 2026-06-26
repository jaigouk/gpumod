import uuid
from collections import deque
from typing import Dict, Optional


class JobQueue:
    def __init__(self):
        self._queue: deque = deque()
        self._results: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append({"job_id": job_id, "data": data})
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        return self._results.get(job_id)

    def _process_next(self) -> Optional[dict]:
        if not self._queue:
            return None
        job = self._queue.popleft()
        result = self._process_job(job)
        self._results[job["job_id"]] = result
        return result

    def _process_job(self, job: dict) -> dict:
        # Placeholder for actual job execution logic
        job_id = job["job_id"]
        data = job["data"]
        # Simulate processing
        return {"status": "completed", "job_id": job_id, "data": data}

    def process_all(self):
        """Process all pending jobs in FIFO order."""
        while self._process_next() is not None:
            pass