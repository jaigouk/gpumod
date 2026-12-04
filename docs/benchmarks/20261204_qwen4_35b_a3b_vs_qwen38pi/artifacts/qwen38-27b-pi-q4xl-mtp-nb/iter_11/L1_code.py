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
        """Process the next job in the queue (for internal use)."""
        with self._lock:
            if not self._queue:
                return None
            job_id, data = self._queue.popleft()
            # Simulate processing - for a basic implementation, we just mark it as processed
            # In a real system, this would invoke some worker function
            self._results[job_id] = {"status": "completed", "data": data}
            self._processed.add(job_id)
            return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            if job_id in self._results:
                return self._results[job_id]
            # Check if the job is still in the queue (not yet processed)
            for jid, _ in self._queue:
                if jid == job_id:
                    return None
            return None

    def process_all(self):
        """Process all jobs currently in the queue."""
        while True:
            with self._lock:
                if not self._queue:
                    break
                job_id, data = self._queue.popleft()
                self._results[job_id] = {"status": "completed", "data": data}
                self._processed.add(job_id)

    def __len__(self):
        with self._lock:
            return len(self._queue)