import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._processed_ids = set()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._processed_ids or job_id in self._results:
                raise ValueError(f"Job ID '{job_id}' already exists")
            self._queue.append((job_id, data))
            return job_id

    def process_next(self) -> None:
        """Process the next job in the queue (FIFO order)."""
        with self._lock:
            if not self._queue:
                return
            job_id, data = self._queue.popleft()
            # Simulate processing: store the result
            self._results[job_id] = {"job_id": job_id, "data": data, "status": "completed"}
            self._processed_ids.add(job_id)

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)