from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Adds a job to the queue."""
        self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Gets the result of a completed job."""
        return self._results.get(job_id)

    def process_next_job(self) -> dict | None:
        """
        Processes the next job in the queue in FIFO order.
        Returns the result of the processed job.
        """
        if not self._queue:
            return None

        job_id, data = self._queue.popleft()

        # Simulate processing by creating a result dictionary
        result = {"status": "completed", "data": data}
        self._results[job_id] = result
        return result