import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._results or any(job[0] == job_id for job in self._queue):
                raise ValueError(f"Job ID '{job_id}' already exists")
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            if job_id in self._results:
                return self._results[job_id]
            return None

    def process_next(self) -> bool:
        """Process the next job in the queue. Returns True if a job was processed, False otherwise."""
        with self._lock:
            if not self._queue:
                return False
            job_id, data = self._queue.popleft()
        # Simulate processing - in a real implementation, this would do actual work
        result = {"status": "completed", "job_id": job_id, "data": data}
        with self._lock:
            self._results[job_id] = result
        return True

    def process_all(self):
        """Process all jobs in the queue."""
        while self.process_next():
            pass