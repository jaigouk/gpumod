from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Adds a job to the queue."""
        self._queue.append(job_id)
        self._jobs[job_id] = data
        return job_id

    def process_next(self):
        """
        Processes the next job in the queue in FIFO order.
        This simulates the processing logic.
        """
        if not self._queue:
            return None

        job_id = self._queue.popleft()
        data = self._jobs.pop(job_id, None)

        if data is not None:
            # Simulate processing the data
            result = {"status": "completed", "original_data": data}
            self._results[job_id] = result
            return job_id
        return None

    def get_result(self, job_id: str) -> dict | None:
        """Returns the result of a completed job, or None if not completed."""
        return self._results.get(job_id)