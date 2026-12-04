import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._thread = None
        self._stop_event = threading.Event()

    def _worker(self):
        while not self._stop_event.is_set():
            try:
                job_id, data = self._queue.popleft()
                # Simulate processing: store the data as result
                with self._lock:
                    self._results[job_id] = {"job_id": job_id, "data": data, "status": "completed"}
            except IndexError:
                # Queue is empty, wait for new jobs or stop signal
                if self._stop_event.wait(timeout=0.1):
                    break

    def start(self):
        if self._thread is None or not self._thread.is_alive():
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
        # Ensure worker is running
        if self._thread is None or not self._thread.is_alive():
            self.start()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)