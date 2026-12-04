from collections import deque
import threading


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._thread = None
        self._stop_event = threading.Event()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if not self._thread or not self._thread.is_alive():
                self._start_worker()
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def _start_worker(self):
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self):
        while not self._stop_event.is_set():
            try:
                with self._lock:
                    if self._queue:
                        job_id, data = self._queue.popleft()
                    else:
                        # Wait for new jobs using a condition variable would be better,
                        # but for simplicity we'll just sleep briefly
                        import time
                        time.sleep(0.01)
                        continue
                # Process the job (simulate processing by storing data as result)
                result = {"status": "completed", "data": data}
                with self._lock:
                    self._results[job_id] = result
            except Exception:
                break

    def stop(self):
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1)

    def __del__(self):
        self.stop()