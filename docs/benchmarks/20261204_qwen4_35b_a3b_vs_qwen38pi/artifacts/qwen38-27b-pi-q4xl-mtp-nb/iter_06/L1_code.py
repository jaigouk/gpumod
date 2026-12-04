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

    def process_next_job(self) -> bool:
        """Process the next job in the queue. Returns True if a job was processed."""
        with self._lock:
            if not self._queue:
                return False
            job_id, data = self._queue.popleft()

        # Simulate processing - in a real implementation, this would do actual work
        result = {"job_id": job_id, "data": data, "status": "completed"}

        with self._lock:
            self._results[job_id] = result

        return True

    def process_all_jobs(self) -> None:
        """Process all jobs currently in the queue."""
        while self.process_next_job():
            pass

    def __len__(self) -> int:
        with self._lock:
            return len(self._queue)

    def is_empty(self) -> bool:
        return len(self) == 0