import threading
from collections import deque
from typing import Optional


class JobQueue:
    def __init__(self):
        self._queue: deque = deque()
        self._results: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
            self._condition.notify()
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            return self._results.get(job_id)

    def process_next_job(self):
        """Process the next job in FIFO order. This is a simple synchronous processor."""
        while True:
            with self._lock:
                while not self._queue:
                    self._condition.wait()
                job_id, data = self._queue.popleft()

            # Simulate processing: for this basic implementation, we just store the result
            # In a real scenario, you would call some worker function here
            result = {"job_id": job_id, "data": data, "status": "completed"}

            with self._lock:
                self._results[job_id] = result

    def start_processing(self):
        """Start a background thread to process jobs."""
        thread = threading.Thread(target=self.process_next_job, daemon=True)
        thread.start()