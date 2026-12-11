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
                raise ValueError(f"Job ID '{job_id}' already exists")
            self._queue.append((job_id, data))
        return job_id

    def _process_next(self):
        with self._lock:
            if not self._queue:
                return None
            job_id, data = self._queue.popleft()
            self._processed.add(job_id)
        # Simulate processing - in a real implementation, this would do actual work
        result = {"status": "completed", "job_id": job_id, "data": data}
        with self._lock:
            self._results[job_id] = result
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        # Process jobs in FIFO order until we find the requested job or queue is empty
        while True:
            with self._lock:
                if job_id in self._results:
                    return self._results[job_id]
                if not self._queue:
                    return None

            processed_id = self._process_next()
            if processed_id is None:
                break

        with self._lock:
            return self._results.get(job_id)