import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._jobs = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._worker_thread = threading.Thread(target=self._worker, daemon=True)
        self._worker_thread.start()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._condition:
            self._jobs.append((job_id, data))
            self._condition.notify()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            result = self._results.get(job_id)
            return dict(result) if result is not None else None

    def _worker(self):
        while True:
            with self._condition:
                while not self._jobs:
                    self._condition.wait()
                job_id, data = self._jobs.popleft()
            result = {
                "job_id": job_id,
                "data": data,
                "status": "completed",
            }
            with self._lock:
                self._results[job_id] = result