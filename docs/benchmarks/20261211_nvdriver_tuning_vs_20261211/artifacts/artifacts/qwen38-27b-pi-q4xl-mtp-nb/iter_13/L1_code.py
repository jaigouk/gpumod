import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._worker_thread = None
        self._stop_event = threading.Event()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._results:
                raise ValueError(f"Job ID '{job_id}' already exists")
            self._queue.append((job_id, data))

        # Start worker thread if not already running
        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._stop_event.clear()
            self._worker_thread = threading.Thread(target=self._process_jobs)
            self._worker_thread.start()

        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def _process_jobs(self):
        while not self._stop_event.is_set():
            with self._lock:
                if not self._queue:
                    break
                job_id, data = self._queue.popleft()

            # Simulate processing the job
            result = self._process_job(job_id, data)

            with self._lock:
                self._results[job_id] = result

    def _process_job(self, job_id: str, data: dict) -> dict:
        """Process a job and return its result."""
        # Basic processing: echo back the data with some metadata
        return {
            "job_id": job_id,
            "status": "completed",
            "data": data
        }

    def stop(self):
        self._stop_event.set()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join()