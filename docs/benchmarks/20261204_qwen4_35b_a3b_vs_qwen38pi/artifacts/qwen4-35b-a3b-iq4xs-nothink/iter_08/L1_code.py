from collections import deque
from typing import Any


class JobQueue:
    """A basic FIFO job queue."""

    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._status = {}  # 'pending', 'processing', 'completed', 'failed'

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        if job_id in self._status:
            raise ValueError(f"Job with id '{job_id}' already exists.")
        self._queue.append((job_id, data))
        self._status[job_id] = "pending"
        self._results[job_id] = None
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Return the result of a completed job, or None if not available."""
        if job_id not in self._status:
            raise KeyError(f"Job '{job_id}' not found.")
        return self._results.get(job_id)

    def process_next(self, handler=None) -> dict | None:
        """Process the next job in the queue.

        Args:
            handler: Optional callable that takes a data dict and returns a result dict.
                     If None, the job's data is returned as-is.

        Returns:
            The result of the processed job, or None if the queue is empty.
        """
        if not self._queue:
            return None

        job_id, data = self._queue.popleft()
        self._status[job_id] = "processing"

        try:
            if handler is not None:
                result = handler(data)
            else:
                result = {"job_id": job_id, "data": data, "status": "success"}
            self._results[job_id] = result
            self._status[job_id] = "completed"
        except Exception as e:
            self._results[job_id] = {"job_id": job_id, "error": str(e), "status": "failed"}
            self._status[job_id] = "failed"

        return self._results[job_id]

    def process_all(self, handler=None) -> list[dict | None]:
        """Process all jobs in the queue. Returns a list of results."""
        results = []
        while self._queue:
            results.append(self.process_next(handler))
        return results

    def pending_count(self) -> int:
        """Return the number of jobs waiting in the queue."""
        return len(self._queue)

    def get_status(self, job_id: str) -> str | None:
        """Return the status of a job."""
        return self._status.get(job_id)