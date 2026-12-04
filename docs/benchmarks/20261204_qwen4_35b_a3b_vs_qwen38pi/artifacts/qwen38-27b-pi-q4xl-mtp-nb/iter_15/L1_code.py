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

    def process_next(self):
        """Process the next job in FIFO order. Returns (job_id, result) or None if queue is empty."""
        with self._lock:
            if not self._queue:
                return None
            job_id, data = self._queue.popleft()

        # Simulate processing - for a real implementation, this would do actual work
        result = {"status": "completed", "job_id": job_id, "input": data}

        with self._lock:
            self._results[job_id] = result

        return (job_id, result)

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def size(self) -> int:
        with self._lock:
            return len(self._queue)

    def is_empty(self) -> bool:
        with self._lock:
            return len(self._queue) == 0