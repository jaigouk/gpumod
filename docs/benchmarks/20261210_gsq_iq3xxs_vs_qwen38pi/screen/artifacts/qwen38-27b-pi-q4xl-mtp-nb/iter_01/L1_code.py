import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._processed_jobs = set()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._results or job_id in self._processed_jobs:
                raise ValueError(f"Job ID '{job_id}' already exists")
            self._queue.append((job_id, data))
            return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            if job_id in self._results:
                return self._results[job_id]
            return None

    def process_next_job(self):
        """Process the next job in the queue (FIFO)."""
        with self._lock:
            if not self._queue:
                return None
            job_id, data = self._queue.popleft()
            # Simulate processing - in a real implementation, this would execute the task
            result = {"job_id": job_id, "status": "completed", "data": data}
            self._results[job_id] = result
            self._processed_jobs.add(job_id)
            return result

    def process_all_jobs(self):
        """Process all jobs in the queue."""
        while True:
            with self._lock:
                if not self._queue:
                    break
            self.process_next_job()