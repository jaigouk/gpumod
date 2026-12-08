from collections import deque
import threading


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

    def process_next(self) -> tuple[str, dict] | None:
        """Process the next job in the queue. Returns (job_id, result) or None if queue is empty."""
        with self._lock:
            if not self._queue:
                return None
            job_id, data = self._queue.popleft()

        # Simulate processing - in a real implementation, this would execute the task
        result = {"status": "completed", "data": data}

        with self._lock:
            self._results[job_id] = result

        return (job_id, result)

    def process_all(self):
        """Process all jobs in the queue."""
        while True:
            with self._lock:
                if not self._queue:
                    break
            self.process_next()