import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._jobs = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._worker_thread = None
        self._running = False

    def _start_worker(self):
        if not self._running:
            self._running = True
            self._worker_thread = threading.Thread(target=self._worker, daemon=True)
            self._worker_thread.start()

    def _worker(self):
        while True:
            with self._condition:
                while not self._jobs and self._running:
                    self._condition.wait()
                if not self._running and not self._jobs:
                    break
                if not self._jobs:
                    continue
                job_id, data = self._jobs.popleft()
            result = {
                "job_id": job_id,
                "data": data,
                "status": "completed",
            }
            with self._lock:
                self._results[job_id] = result

    def add_job(self, job_id: str, data: dict) -> str:
        with self._condition:
            self._jobs.append((job_id, data))
            self._condition.notify()
        self._start_worker()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)