import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker_thread = None
        self._start_worker()

    def _start_worker(self):
        self._worker_thread = threading.Thread(target=self._process_jobs, daemon=True)
        self._worker_thread.start()

    def _process_jobs(self):
        while not self._stop_event.is_set():
            try:
                job_id, data = self._queue.popleft()
                result = self._execute_job(job_id, data)
                with self._lock:
                    self._results[job_id] = result
            except IndexError:
                import time
                time.sleep(0.01)

    def _execute_job(self, job_id: str, data: dict) -> dict:
        # Simulate processing; in a real system this would do actual work
        return {"job_id": job_id, "status": "completed", "data": data}

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def stop(self):
        self._stop_event.set()
        if self._worker_thread:
            self._worker_thread.join()