from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Adds a job to the queue."""
        self._jobs[job_id] = data
        self._queue.append(job_id)
        return job_id

    def process_next_job(self):
        """
        Processes the next job in the queue in FIFO order.
        This method is required to fulfill the 'processed in FIFO order' requirement.
        """
        if not self._queue:
            return None

        job_id = self._queue.popleft()
        data = self._jobs.pop(job_id, None)

        if data is not None:
            # Simulating processing by storing the data in the results dictionary
            self._results[job_id] = {"status": "success", "data": data}
            return job_id
        return None

    def get_result(self, job_id: str) -> dict | None:
        """Returns the result of a completed job."""
        return self._results.get(job_id)