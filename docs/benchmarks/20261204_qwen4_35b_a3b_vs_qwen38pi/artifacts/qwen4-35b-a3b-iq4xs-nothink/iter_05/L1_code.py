from collections import deque


class JobQueue:
    """A basic FIFO job queue with result storage."""

    def __init__(self):
        self._queue = deque()
        self._jobs = {}  # job_id -> {"data": dict, "result": dict | None}

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue. Returns the job_id."""
        if job_id in self._jobs:
            raise ValueError(f"Duplicate job_id: {job_id}")
        self._jobs[job_id] = {"data": data, "result": None}
        self._queue.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Get the result of a completed job. Returns None if not found or incomplete."""
        job = self._jobs.get(job_id)
        if job is None:
            return None
        return job["result"]

    def process_next(self, handler=None):
        """Process the next job in FIFO order. If no handler provided, uses default."""
        if not self._queue:
            return None

        job_id = self._queue.popleft()
        job_data = self._jobs[job_id]["data"]

        if handler is not None:
            result = handler(job_id, job_data)
        else:
            result = {"job_id": job_id, "status": "completed", "output": job_data}

        self._jobs[job_id]["result"] = result
        return job_id

    def process_all(self, handler=None):
        """Process all jobs in the queue."""
        processed = []
        while self._queue:
            processed.append(self.process_next(handler))
        return processed

    def pending_count(self) -> int:
        """Return number of unprocessed jobs."""
        return len(self._queue)

    def is_complete(self, job_id: str) -> bool:
        """Check if a job has been processed."""
        job = self._jobs.get(job_id)
        return job is not None and job["result"] is not None