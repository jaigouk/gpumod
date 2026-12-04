import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._results:
                raise ValueError(f"Job with id '{job_id}' already exists")
            self._queue.append((job_id, data))
            return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            if job_id in self._results:
                return self._results[job_id]
            return None

    def process_next(self) -> dict | None:
        """Process the next job in the queue (FIFO). Returns the result or None if empty."""
        with self._lock:
            if not self._queue:
                return None
            job_id, data = self._queue.popleft()
            # Process the job - for this basic implementation, we just store the data as result
            result = {"job_id": job_id, "status": "completed", "data": data}
            self._results[job_id] = result
            return result

    def process_all(self) -> list:
        """Process all jobs in the queue. Returns list of results."""
        results = []
        while True:
            result = self.process_next()
            if result is None:
                break
            results.append(result)
        return results