import uuid
from collections import deque
from typing import Deque, Optional


class JobQueue:
    def __init__(self):
        self._queue: Deque[_Job] = deque()

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue, return job_id."""
        self._queue.append(_Job(job_id, data))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Get the result of a completed job."""
        for job in self._queue:
            if job.status == "completed":
                if job.job_id == job_id:
                    return job.result
        return None


class _Job:
    def __init__(self, job_id: str, data: dict):
        self.job_id = job_id
        self.data = data
        self.result: Optional[dict] = None
        self.status: str = "pending"

    def set_result(self, result: dict):
        self.result = result
        self.status = "completed"