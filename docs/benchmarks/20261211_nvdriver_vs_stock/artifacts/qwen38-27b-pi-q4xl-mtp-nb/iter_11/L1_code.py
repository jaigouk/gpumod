import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._results or any(j[0] == job_id for j in self._queue):
                raise ValueError(f"Job ID '{job_id}' already exists")
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def process_next(self):
        """Process the next job in the queue (FIFO)."""
        with self._lock:
            if not self._queue:
                return None
            job_id, data = self._queue.popleft()

        # Simulate processing - in a real implementation, this would do actual work
        result = {"job_id": job_id, "status": "completed", "data": data}

        with self._lock:
            self._results[job_id] = result

        return job_id