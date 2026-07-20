from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._jobs[job_id] = data
        self._queue.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)

    def process_next_job(self):
        """
        Processes the next job in the queue following FIFO order.
        """
        if not self._queue:
            return None

        job_id = self._queue.popleft()
        job_data = self._jobs.pop(job_id)

        # Simulate job processing logic
        result = {"status": "completed", "data": job_data}
        self._results[job_id] = result
        return result