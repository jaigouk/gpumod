import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._processing = False
        self._stop_event = threading.Event()
        self._thread = None

    def _process_jobs(self):
        while not self._stop_event.is_set():
            with self._lock:
                if self._queue:
                    job_id, data = self._queue.popleft()
                else:
                    # Wait for a new job or stop event
                    self._lock.release()
                    # Use a short sleep to avoid busy waiting
                    import time
                    time.sleep(0.01)
                    with self._lock:
                        continue
            # Process the job (simulated processing)
            result = {"job_id": job_id, "data": data, "status": "completed"}
            with self._lock:
                self._results[job_id] = result

    def start_processing(self):
        if not self._processing:
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._process_jobs, daemon=True)
            self._thread.start()
            self._processing = True

    def stop_processing(self):
        if self._processing:
            self._stop_event.set()
            if self._thread:
                self._thread.join(timeout=1.0)
            self._processing = False

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
        # Auto-start processing if not already started
        if not self._processing:
            self.start_processing()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)