import threading
from collections import deque
from typing import Optional


class JobQueue:
    def __init__(self):
        self._jobs = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._worker_thread = threading.Thread(target=self._worker, daemon=True)
        self._worker_thread.start()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._not_empty:
            self._jobs.append((job_id, data))
            self._not_empty.notify()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def _worker(self):
        while True:
            with self._not_empty:
                while not self._jobs:
                    self._not_empty.wait()
                job_id, data = self._jobs.popleft()
            result = {"status": "completed", "job_id": job_id, "data": data}
            with self._lock:
                self._results[job_id] = result