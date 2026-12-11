from collections import deque
import threading


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._results:
                raise ValueError(f"Job ID '{job_id}' already exists")
            self._queue.append((job_id, data))
        return job_id

    def _process_jobs(self):
        while True:
            with self._lock:
                if not self._queue:
                    break
                job_id, data = self._queue.popleft()
            # Simulate processing - in a real implementation, this would do actual work
            result = {"status": "completed", "data": data}
            with self._lock:
                self._results[job_id] = result

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def start_processing(self):
        """Start processing jobs in a background thread."""
        thread = threading.Thread(target=self._process_jobs, daemon=True)
        thread.start()
        return thread

    def process_all(self):
        """Process all currently queued jobs synchronously."""
        self._process_jobs()