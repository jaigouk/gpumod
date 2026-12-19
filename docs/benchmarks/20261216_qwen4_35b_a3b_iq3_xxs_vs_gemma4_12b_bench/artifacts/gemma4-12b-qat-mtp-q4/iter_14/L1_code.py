from collections import deque

class JobQueue:
    def __init__(self):
        # Internal queue to store jobs in FIFO order
        self._queue = deque()
        # Internal storage for completed job results
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return the job_id."""
        self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Get the result of a completed job by its job_id."""
        return self._results.get(job_id)

    def process_jobs(self):
        """
        Internal/Helper method to process jobs in FIFO order.
        This fulfills the requirement that jobs are processed FIFO.
        """
        while self._queue:
            job_id, data = self._queue.popleft()
            # Simulate job processing logic here
            self._results[job_id] = {"status": "completed", "data": data}