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
            self._processed.add(job_id)
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            if job_id in self._results:
                return self._results[job_id]
            return None

    def process_next(self) -> tuple[str, dict] | None:
        """Process the next job in the queue (FIFO). Returns (job_id, data) or None if empty."""
        with self._lock:
            if not self._queue:
                return None
            job_id, data = self._queue.popleft()
            # Simulate processing by storing a result
            result = {"status": "completed", "data": data}
            self._results[job_id] = result
            return job_id, data

    def process_all(self) -> list[tuple[str, dict]]:
        """Process all jobs in the queue. Returns list of (job_id, data) processed."""
        results = []
        while True:
            processed = self.process_next()
            if processed is None:
                break
            results.append(processed)
        return results

    def __len__(self):
        with self._lock:
            return len(self._queue)

    def __bool__(self):
        return len(self) > 0