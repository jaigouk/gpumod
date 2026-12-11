import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._processed = set()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
            return job_id

    def _process_next(self):
        with self._lock:
            if not self._queue:
                return None
            job_id, data = self._queue.popleft()
            # Simulate processing by storing the result
            self._results[job_id] = {"job_id": job_id, "data": data, "status": "completed"}
            self._processed.add(job_id)
            return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            # Process all pending jobs until we find this one or run out
            while True:
                if job_id in self._results:
                    return self._results[job_id]
                if not self._queue:
                    break
                self._process_next()
            return self._results.get(job_id)

    def process_all(self):
        """Process all pending jobs."""
        with self._lock:
            while self._queue:
                self._process_next()