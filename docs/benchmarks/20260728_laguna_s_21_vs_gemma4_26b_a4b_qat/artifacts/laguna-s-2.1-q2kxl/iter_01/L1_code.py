from collections import deque
import threading

class JobQueue:
    def __init__(self):
        self._jobs = deque()
        self._results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._jobs.append((job_id, data))
            return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)