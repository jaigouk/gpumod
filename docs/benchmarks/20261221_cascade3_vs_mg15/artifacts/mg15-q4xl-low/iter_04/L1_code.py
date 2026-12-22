import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._jobs = deque()
        self._results = {}
        self._pending = set()
        self._lock = threading.Lock()
        self._worker_thread = threading.Thread(target=self._worker, daemon=True)
        self._worker_thread.start()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._jobs.append((job_id, data))
            self._pending.add(job_id)
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def _worker(self):
        while True:
            with self._lock:
                if not self._jobs:
                    continue
                job_id, data = self._jobs.popleft()
            result = {"job_id": job_id, "data": data, "status": "completed"}
            with self._lock:
                self._results[job_id] = result
                self._pending.discard(job_id)