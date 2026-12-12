from collections import deque
import threading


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
                raise ValueError(f"Job {job_id} already exists")
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def process_job(self, job_id: str, data: dict):
        """Process a single job. Override this method for custom processing."""
        # Default implementation: just store the data as result
        with self._lock:
            self._results[job_id] = {"status": "completed", "data": data}

    def start_processing(self):
        """Start the background processing thread."""
        if self._processing:
            return
        self._processing = True
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self):
        while True:
            with self._lock:
                if not self._queue:
                    # Wait for new jobs or stop
                    break
                job_id, data = self._queue.popleft()

            self.process_job(job_id, data)

    def stop_processing(self):
        """Stop the background processing thread."""
        self._processing = False
        if self._thread and self._thread.is_alive():
            self._thread.join()

    def __del__(self):
        self.stop_processing()