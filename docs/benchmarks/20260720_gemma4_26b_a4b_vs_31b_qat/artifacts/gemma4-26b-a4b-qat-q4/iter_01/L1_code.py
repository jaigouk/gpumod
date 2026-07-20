from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Adds a job to the queue and returns the job_id."""
        self._queue.append((job_id, data))
        return job_id

    def process_next_job(self, task_func):
        """
        Processes the next job in the queue in FIFO order.
        task_func should take the job data as input and return a dict.
        """
        if self._queue:
            job_id, data = self._queue.popleft()
            result = task_func(data)
            self._results[job_id] = result

    def get_result(self, job_id: str) -> dict | None:
        """Returns the result of a completed job, or None if not found."""
        return self._results.get(job_id)