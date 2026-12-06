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
            self._queue.append((job_id, data))
            return job_id

    def _process_next(self):
        """Process the next job in the queue (FIFO)."""
        with self._lock:
            if not self._queue:
                return None
            job_id, data = self._queue.popleft()

        # Simulate processing - for a basic implementation, we just store the result
        # In a real system, this would be where actual work happens
        result = {"job_id": job_id, "status": "completed", "data": data}

        with self._lock:
            self._results[job_id] = result
            self._processed.add(job_id)

        return result

    def process_all(self):
        """Process all jobs in the queue."""
        while True:
            with self._lock:
                if not self._queue:
                    break
            self._process_next()

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def __len__(self):
        with self._lock:
            return len(self._queue)

    def is_empty(self) -> bool:
        with self._lock:
            return len(self._queue) == 0