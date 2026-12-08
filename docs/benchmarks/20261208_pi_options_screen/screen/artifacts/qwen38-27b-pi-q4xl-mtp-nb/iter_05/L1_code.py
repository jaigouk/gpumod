import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop_event = threading.Event()
        self._worker_thread = threading.Thread(target=self._worker, daemon=True)
        self._worker_thread.start()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
        self._event.set()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def _worker(self):
        while not self._stop_event.is_set():
            self._event.wait()
            self._event.clear()
            with self._lock:
                if self._queue:
                    job_id, data = self._queue.popleft()
            # Simulate processing the job
            result = self._process_job(job_id, data)
            with self._lock:
                self._results[job_id] = result

    def _process_job(self, job_id: str, data: dict) -> dict:
        # Basic processing: just return the data as-is for now
        return {"job_id": job_id, "data": data, "status": "completed"}

    def stop(self):
        self._stop_event.set()
        self._event.set()
        if self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1)

    def __del__(self):
        self.stop()