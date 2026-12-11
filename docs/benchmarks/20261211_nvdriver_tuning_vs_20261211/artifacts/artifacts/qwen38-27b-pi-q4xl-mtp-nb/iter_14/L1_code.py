import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._results:
                raise ValueError(f"Job with id '{job_id}' already exists")
            self._queue.append((job_id, data))
            return job_id

    def process_next(self):
        """Process the next job in the queue. Called by worker threads."""
        with self._lock:
            if not self._queue:
                return None
            job_id, data = self._queue.popleft()

        # Simulate processing - in a real implementation, this would do actual work
        result = {"status": "completed", "data": data}

        with self._lock:
            self._results[job_id] = result

        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def __len__(self):
        with self._lock:
            return len(self._queue)

    @property
    def pending_jobs(self):
        with self._lock:
            return list(self._queue)