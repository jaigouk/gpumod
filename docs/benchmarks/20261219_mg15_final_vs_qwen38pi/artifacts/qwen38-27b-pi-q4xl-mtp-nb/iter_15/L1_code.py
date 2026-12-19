import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._processing = False
        self._thread = None

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._results:
                raise ValueError(f"Job ID '{job_id}' already exists")
            self._queue.append((job_id, data))
            return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def _process_jobs(self):
        while True:
            with self._lock:
                if not self._queue:
                    break
                job_id, data = self._queue.popleft()
            # Simulate processing - in a real implementation, this would execute the task
            result = {"status": "completed", "job_id": job_id, "data": data}
            with self._lock:
                self._results[job_id] = result

    def process_all(self):
        """Process all currently queued jobs."""
        self._process_jobs()

    def start_processing(self):
        """Start background processing thread."""
        if not self._processing:
            self._processing = True
            self._thread = threading.Thread(target=self._process_loop, daemon=True)
            self._thread.start()

    def _process_loop(self):
        while self._processing:
            with self._lock:
                if not self._queue:
                    break
                job_id, data = self._queue.popleft()
            result = {"status": "completed", "job_id": job_id, "data": data}
            with self._lock:
                self._results[job_id] = result

    def stop_processing(self):
        """Stop background processing thread."""
        self._processing = False
        if self._thread and self._thread.is_alive():
            self._thread.join()