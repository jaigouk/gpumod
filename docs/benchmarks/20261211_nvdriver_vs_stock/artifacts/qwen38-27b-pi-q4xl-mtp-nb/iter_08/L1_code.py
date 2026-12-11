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
            return self._results.get(job_id)

    def process_next(self) -> None:
        """Process the next job in the queue (for internal use or manual triggering)."""
        with self._lock:
            if not self._queue:
                return
            job_id, data = self._queue.popleft()
        # Simulate processing: just store a result
        result = {"job_id": job_id, "data": data, "status": "completed"}
        with self._lock:
            self._results[job_id] = result

    def process_all(self) -> None:
        """Process all pending jobs in FIFO order."""
        while True:
            with self._lock:
                if not self._queue:
                    break
                job_id, data = self._queue.popleft()
            # Simulate processing
            result = {"job_id": job_id, "data": data, "status": "completed"}
            with self._lock:
                self._results[job_id] = result