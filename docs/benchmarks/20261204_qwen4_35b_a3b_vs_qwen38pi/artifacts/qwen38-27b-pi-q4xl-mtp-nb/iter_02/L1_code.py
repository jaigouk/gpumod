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
            if job_id in self._results or job_id in self._processed:
                raise ValueError(f"Job with id '{job_id}' already exists")
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            if job_id in self._results:
                return self._results[job_id]
            return None

    def process_next(self) -> bool:
        """Process the next job in the queue. Returns True if a job was processed, False if queue is empty."""
        with self._lock:
            if not self._queue:
                return False
            job_id, data = self._queue.popleft()
            # Simulate processing by storing a result
            self._results[job_id] = {"status": "completed", "data": data}
            self._processed.add(job_id)
        return True

    def process_all(self):
        """Process all jobs in the queue."""
        while self.process_next():
            pass