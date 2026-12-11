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
            if job_id in self._results:
                return self._results[job_id]
            return None

    def _process_next_job(self):
        """Process the next job in the queue (FIFO)."""
        with self._lock:
            if not self._queue:
                return
            job_id, data = self._queue.popleft()

        # Simulate processing - for a basic implementation, we just mark it as done
        # In a real implementation, you'd process the data here
        result = {"status": "completed", "data": data}

        with self._lock:
            self._results[job_id] = result

    def start_processing(self):
        """Start processing jobs from the queue."""
        while True:
            self._process_next_job()