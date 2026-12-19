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
            # Process the job immediately (synchronous processing for basic implementation)
            self._process_jobs()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def _process_jobs(self):
        while self._queue:
            job_id, data = self._queue.popleft()
            # Simulate processing the job
            result = {"job_id": job_id, "status": "completed", "data": data}
            self._results[job_id] = result