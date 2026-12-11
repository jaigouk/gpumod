from collections import deque
import threading


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self):
        while not self._stop_event.is_set():
            try:
                job_id, data = self._queue.popleft()
            except IndexError:
                # Wait for a job to be added or stop event
                self._wait_for_job()
                continue
            result = self._process_job(job_id, data)
            with self._lock:
                self._results[job_id] = result

    def _wait_for_job(self):
        while not self._stop_event.is_set():
            if self._queue:
                return
            # Use a short sleep to avoid busy waiting
            import time
            time.sleep(0.01)

    def _process_job(self, job_id: str, data: dict) -> dict:
        # Basic processing: just echo back the data with status
        return {
            "job_id": job_id,
            "status": "completed",
            "data": data
        }

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def stop(self):
        self._stop_event.set()
        self._thread.join(timeout=1.0)