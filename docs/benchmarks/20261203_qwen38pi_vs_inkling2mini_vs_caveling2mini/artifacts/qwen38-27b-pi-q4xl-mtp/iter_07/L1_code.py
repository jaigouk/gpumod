import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._running = True
        self._worker_thread = threading.Thread(target=self._process_jobs, daemon=True)
        self._worker_thread.start()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
            self._condition.notify()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def _process_jobs(self):
        while True:
            with self._condition:
                while not self._queue and self._running:
                    self._condition.wait()
                if not self._running and not self._queue:
                    break
                job_id, data = self._queue.popleft()
            # Simulate processing the job
            result = {"job_id": job_id, "status": "completed", "data": data}
            with self._lock:
                self._results[job_id] = result

    def stop(self):
        with self._condition:
            self._running = False
            self._condition.notify_all()
        if self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1)