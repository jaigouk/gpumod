import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._worker_thread = None
        self._running = False

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._results or any(j[0] == job_id for j in self._queue):
                raise ValueError(f"Job ID '{job_id}' already exists")
            self._queue.append((job_id, data))
            self._condition.notify()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            if job_id in self._results:
                return self._results[job_id]
            return None

    def _process_job(self, job_id: str, data: dict):
        # Simulate processing; for basic implementation, just store the result
        result = {"job_id": job_id, "data": data, "status": "completed"}
        with self._lock:
            self._results[job_id] = result

    def _worker(self):
        while True:
            with self._condition:
                while not self._queue and self._running:
                    self._condition.wait()
                if not self._running and not self._queue:
                    break
                if self._queue:
                    job_id, data = self._queue.popleft()
            # Process outside the lock to avoid blocking
            self._process_job(job_id, data)

    def start(self):
        with self._lock:
            if self._running:
                return
            self._running = True
            self._worker_thread = threading.Thread(target=self._worker, daemon=True)
            self._worker_thread.start()

    def stop(self):
        with self._condition:
            self._running = False
            self._condition.notify_all()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join()

    def __del__(self):
        self.stop()