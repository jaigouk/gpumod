import threading
from collections import deque
from typing import Optional


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._processing = False

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            return self._results.get(job_id)

    def process_jobs(self):
        """Process all jobs in the queue in FIFO order."""
        while True:
            with self._lock:
                if not self._queue:
                    break
                job_id, data = self._queue.popleft()

            # Simulate processing by storing the data as the result
            # In a real implementation, this would execute the actual job logic
            result = {"job_id": job_id, "data": data}

            with self._lock:
                self._results[job_id] = result