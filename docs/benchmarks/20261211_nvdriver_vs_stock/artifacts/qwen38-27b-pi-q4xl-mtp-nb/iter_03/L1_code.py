import threading
from collections import deque
from typing import Optional


class JobQueue:
    def __init__(self):
        self._queue: deque[tuple[str, dict]] = deque()
        self._results: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
            self._condition.notify()
            return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            if job_id in self._results:
                return self._results[job_id]
            return None

    def process_next(self) -> Optional[tuple[str, dict]]:
        """Process the next job in FIFO order. Returns (job_id, data) or None if queue is empty."""
        with self._lock:
            while not self._queue:
                # In a real implementation, this would wait for new jobs
                break
            if self._queue:
                job_id, data = self._queue.popleft()
                return job_id, data
            return None

    def process_all(self):
        """Process all pending jobs in FIFO order."""
        while True:
            result = self.process_next()
            if result is None:
                break
            job_id, data = result
            # Simulate processing and store result
            self._results[job_id] = {"status": "completed", "data": data}