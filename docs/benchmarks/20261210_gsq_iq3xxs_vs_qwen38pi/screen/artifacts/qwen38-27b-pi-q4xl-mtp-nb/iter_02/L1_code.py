import threading
from collections import deque
from typing import Optional


class JobQueue:
    def __init__(self):
        self._queue: deque = deque()
        self._results: dict[str, dict] = {}
        self._lock = threading.Lock()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            if job_id in self._results:
                return self._results[job_id]
            return None

    def _process_next_job(self):
        """Process the next job in the queue (FIFO)."""
        with self._lock:
            if not self._queue:
                return None
            job_id, data = self._queue.popleft()

        # Simulate processing the job and storing the result
        result = {"status": "completed", "job_id": job_id, "data": data}

        with self._lock:
            self._results[job_id] = result

        return result

    def process_all(self):
        """Process all jobs in the queue."""
        while True:
            with self._lock:
                if not self._queue:
                    break
            self._process_next_job()