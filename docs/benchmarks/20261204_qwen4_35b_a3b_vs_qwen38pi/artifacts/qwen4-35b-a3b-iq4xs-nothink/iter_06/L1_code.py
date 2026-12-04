from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return the job_id."""
        if job_id in self._results or any(job[0] == job_id for job in self._queue):
            raise ValueError(f"Job with id '{job_id}' already exists.")
        self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Get the result of a completed job. Returns None if not yet processed."""
        return self._results.get(job_id)

    def process_next(self, handler=None) -> dict | None:
        """Process the next job in FIFO order. Returns the result or None if empty."""
        if not self._queue:
            return None
        job_id, data = self._queue.popleft()
        if handler is not None:
            result = handler(data)
        else:
            result = {"job_id": job_id, "status": "completed", "data": data}
        self._results[job_id] = result
        return result

    def process_all(self, handler=None):
        """Process all jobs in the queue."""
        while self._queue:
            self.process_next(handler)

    def pending_count(self) -> int:
        """Return the number of jobs waiting to be processed."""
        return len(self._queue)