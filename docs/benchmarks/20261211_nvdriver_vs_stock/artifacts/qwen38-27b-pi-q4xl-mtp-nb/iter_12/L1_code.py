import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._processing_lock = threading.Lock()
        self._running = True

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._results or any(j[0] == job_id for j in self._queue):
                raise ValueError(f"Job ID '{job_id}' already exists")
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def _process_job(self, job_id: str, data: dict):
        # Simulate processing by returning the data as result
        result = {"status": "completed", "data": data}
        with self._lock:
            self._results[job_id] = result

    def process_queue(self):
        """Process all jobs in the queue in FIFO order."""
        while True:
            with self._lock:
                if not self._queue:
                    break
                job_id, data = self._queue.popleft()
            self._process_job(job_id, data)

    def start_processing(self):
        """Start processing jobs in a background thread."""
        t = threading.Thread(target=self.process_queue, daemon=True)
        t.start()
        return t