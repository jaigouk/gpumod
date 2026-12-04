from collections import deque
from typing import Dict, Any, Optional


class JobQueue:
    def __init__(self):
        self._queue = deque()          # FIFO order
        self._jobs: Dict[str, dict] = {}
        self._results: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs:
            raise ValueError(f"Job ID '{job_id}' already exists")
        self._jobs[job_id] = {"id": job_id, "data": data, "status": "pending"}
        self._queue.append(job_id)
        return job_id

    def process_next(self) -> Optional[str]:
        """Process the next pending job in FIFO order. Returns job_id or None."""
        if not self._queue:
            return None
        job_id = self._queue.popleft()
        job = self._jobs[job_id]
        job["status"] = "completed"
        self._results[job_id] = {
            "job_id": job_id,
            "status": "completed",
            "data": job["data"],
        }
        return job_id

    def process_all(self) -> None:
        """Process all pending jobs in FIFO order."""
        while self._queue:
            self.process_next()

    def get_result(self, job_id: str) -> Optional[dict]:
        return self._results.get(job_id)