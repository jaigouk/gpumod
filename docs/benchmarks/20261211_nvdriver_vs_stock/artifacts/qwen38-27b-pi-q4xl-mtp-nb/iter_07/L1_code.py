import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker_thread = None

    def _worker(self):
        while not self._stop_event.is_set():
            try:
                with self._lock:
                    if self._queue:
                        job_id, data = self._queue.popleft()
                    else:
                        break
            except IndexError:
                continue

            # Simulate processing the job
            result = {"status": "completed", "job_id": job_id, "data": data}

            with self._lock:
                self._results[job_id] = result

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if not self._worker_thread or not self._worker_thread.is_alive():
                self._stop_event.clear()
                self._worker_thread = threading.Thread(target=self._worker)
                self._worker_thread.start()
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def wait_for_completion(self, timeout: float = 1.0):
        """Wait for all jobs to complete."""
        deadline = threading.Event()

        def _wait():
            while True:
                with self._lock:
                    if not self._queue and (self._worker_thread is None or not self._worker_thread.is_alive()):
                        break
                import time
                time.sleep(0.01)
            deadline.set()

        waiter = threading.Thread(target=_wait, daemon=True)
        waiter.start()
        waiter.join(timeout=timeout)