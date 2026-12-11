import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._processed_jobs = set()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            if job_id in self._results:
                return self._results[job_id]
            return None

    def _process_jobs(self):
        """Process jobs from the queue in FIFO order."""
        while True:
            with self._lock:
                if not self._queue:
                    break
                job_id, data = self._queue.popleft()
            # Process the job (simulate processing)
            result = self._process_job(job_id, data)
            with self._lock:
                self._results[job_id] = result

    def _process_job(self, job_id: str, data: dict) -> dict:
        """Process a single job and return the result."""
        # Simulate job processing
        return {"job_id": job_id, "data": data, "status": "completed"}

    def process_all(self):
        """Process all jobs in the queue."""
        self._process_jobs()

    def start_processing(self):
        """Start a background thread to process jobs."""
        thread = threading.Thread(target=self._process_jobs, daemon=True)
        thread.start()