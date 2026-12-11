import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._thread = None
        self._stop_event = threading.Event()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
        if self._thread is None or not self._thread.is_alive():
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._process_jobs, daemon=True)
            self._thread.start()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def _process_jobs(self):
        while not self._stop_event.is_set():
            try:
                with self._lock:
                    if self._queue:
                        job_id, data = self._queue.popleft()
                    else:
                        break
            except Exception:
                break

            # Simulate processing: store the data as the result
            result = {"job_id": job_id, "data": data}
            with self._lock:
                self._results[job_id] = result

        self._stop_event.set()