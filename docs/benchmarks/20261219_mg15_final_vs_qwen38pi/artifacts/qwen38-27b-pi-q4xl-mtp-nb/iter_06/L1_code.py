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
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def process_next_job(self):
        """Process the next job in the queue (for testing/manual processing)."""
        with self._lock:
            if not self._queue:
                return None
            job_id, data = self._queue.popleft()

        # Simulate processing - in a real implementation, this would do actual work
        result = {"job_id": job_id, "status": "completed", "data": data}

        with self._lock:
            self._results[job_id] = result

        return result

    def process_all(self):
        """Process all jobs in the queue."""
        results = []
        while True:
            result = self.process_next_job()
            if result is None:
                break
            results.append(result)
        return results

    def __len__(self):
        with self._lock:
            return len(self._queue)

    def empty(self) -> bool:
        with self._lock:
            return len(self._queue) == 0