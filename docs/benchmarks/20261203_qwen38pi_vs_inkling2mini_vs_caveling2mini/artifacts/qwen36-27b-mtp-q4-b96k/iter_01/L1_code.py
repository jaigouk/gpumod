import threading
import time
from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._process_loop, daemon=True)
        self._worker.start()

    def _process_loop(self):
        while True:
            job = None
            with self._lock:
                if self._queue:
                    job = self._queue.popleft()
            if job:
                job_id, data = job
                with self._lock:
                    self._results[job_id] = {"status": "completed", "data": data}
            else:
                time.sleep(0.1)

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)