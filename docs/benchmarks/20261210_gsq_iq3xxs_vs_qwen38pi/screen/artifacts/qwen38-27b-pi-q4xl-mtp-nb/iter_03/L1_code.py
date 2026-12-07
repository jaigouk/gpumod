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

    def process_jobs(self):
        """Process all jobs in the queue (FIFO order)."""
        while True:
            with self._lock:
                if not self._queue:
                    break
                job_id, data = self._queue.popleft()
            # Simulate processing
            result = self._process_job(data)
            with self._lock:
                self._results[job_id] = result

    def _process_job(self, data: dict) -> dict:
        """Simulate job processing. Returns a result dict."""
        return {"status": "completed", "data": data}