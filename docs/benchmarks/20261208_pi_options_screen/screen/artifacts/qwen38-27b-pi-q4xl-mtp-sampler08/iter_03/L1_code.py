from collections import deque
import threading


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

    def process_job(self, job_id: str, data: dict) -> dict:
        """Process a job and return the result. This is called by the worker."""
        result = {"status": "completed", "input": data}
        with self._lock:
            self._results[job_id] = result
            self._processed.add(job_id)
        return result

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def _process_next(self) -> tuple[str, dict] | None:
        """Process the next job in the queue (FIFO). Returns (job_id, data) or None if empty."""
        with self._lock:
            if self._queue:
                job_id, data = self._queue.popleft()
                return job_id, data
            return None