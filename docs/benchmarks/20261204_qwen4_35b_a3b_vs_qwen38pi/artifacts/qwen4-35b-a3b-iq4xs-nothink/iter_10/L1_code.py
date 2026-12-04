from collections import deque
from typing import Any


class JobQueue:
    """A basic FIFO job queue."""

    def __init__(self):
        self._queue = deque()          # pending jobs
        self._jobs = {}                # job_id -> job record
        self._results = {}             # job_id -> result dict

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs:
            raise ValueError(f"Duplicate job_id: {job_id}")
        self._jobs[job_id] = {"id": job_id, "data": data, "status": "pending"}
        self._queue.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        result = self._results.get(job_id)
        if result is not None:
            return result
        job = self._jobs.get(job_id)
        if job and job["status"] == "pending":
            return None
        return None

    def process_next(self, handler=None) -> str | None:
        """Process the next job in FIFO order. Returns job_id or None if empty."""
        if not self._queue:
            return None

        job_id = self._queue.popleft()
        job = self._jobs[job_id]

        try:
            if handler:
                result = handler(job["data"])
            else:
                result = {"job_id": job_id, "data": job["data"], "status": "completed"}
            job["status"] = "completed"
            self._results[job_id] = result
        except Exception as e:
            job["status"] = "failed"
            self._results[job_id] = {"job_id": job_id, "error": str(e), "status": "failed"}

        return job_id

    def process_all(self, handler=None):
        """Process all pending jobs in FIFO order."""
        processed = []
        while self._queue:
            job_id = self.process_next(handler)
            processed.append(job_id)
        return processed

    @property
    def pending_count(self) -> int:
        return len(self._queue)

    def __len__(self) -> int:
        return len(self._jobs)