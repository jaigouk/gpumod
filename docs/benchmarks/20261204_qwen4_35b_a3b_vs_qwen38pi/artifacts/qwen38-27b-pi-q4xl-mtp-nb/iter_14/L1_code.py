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
                raise ValueError(f"Job with id {job_id} already exists")
            self._queue.append((job_id, data))
        return job_id

    def process_job(self, job_id: str, data: dict) -> dict:
        """Process a single job and store its result."""
        # Simulate processing; in a real implementation, this would do actual work
        result = {"status": "completed", "job_id": job_id, "data": data}
        with self._lock:
            self._results[job_id] = result
            self._processed_jobs.add(job_id)
        return result

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            if job_id in self._results:
                return self._results[job_id]
            return None

    def process_all(self):
        """Process all jobs in the queue in FIFO order."""
        while True:
            with self._lock:
                if not self._queue:
                    break
                job_id, data = self._queue.popleft()
            self.process_job(job_id, data)

    def __len__(self):
        with self._lock:
            return len(self._queue)

    def is_empty(self) -> bool:
        with self._lock:
            return len(self._queue) == 0