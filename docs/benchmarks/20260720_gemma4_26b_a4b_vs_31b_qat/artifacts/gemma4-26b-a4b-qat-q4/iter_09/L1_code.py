from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append((job_id, data))
        return job_id

    def process_next_job(self, func):
        """
        Processes the next job in the queue using the provided function.
        """
        if not self._queue:
            return

        job_id, data = self._queue.popleft()
        try:
            result = func(data)
            self._results[job_id] = result
        except Exception as e:
            self._results[job_id] = {"error": str(e)}

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)