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
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            if job_id in self._results:
                return self._results[job_id]
            return None

    def _process_job(self, job_id: str, data: dict):
        # Simulate processing
        result = {"status": "completed", "data": data}
        with self._lock:
            self._results[job_id] = result
            self._processed.add(job_id)

    def process_all(self):
        """Process all jobs in the queue."""
        while True:
            with self._lock:
                if not self._queue:
                    break
                job_id, data = self._queue.popleft()
            self._process_job(job_id, data)

    def process_next(self) -> bool:
        """Process the next job in the queue. Returns True if a job was processed."""
        with self._lock:
            if not self._queue:
                return False
            job_id, data = self._queue.popleft()
        self._process_job(job_id, data)
        return True

    def __len__(self):
        with self._lock:
            return len(self._queue)

    def is_empty(self) -> bool:
        with self._lock:
            return len(self._queue) == 0