import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            if job_id in self._results:
                return self._results[job_id]
            return None

    def process_next(self) -> None:
        """Process the next job in the queue (FIFO order)."""
        with self._lock:
            if not self._queue:
                return
            job_id, data = self._queue.popleft()
        # Simulate processing - in a real implementation, this would do actual work
        # For this basic implementation, we store the input data as the result
        with self._lock:
            self._results[job_id] = {"job_id": job_id, "data": data}