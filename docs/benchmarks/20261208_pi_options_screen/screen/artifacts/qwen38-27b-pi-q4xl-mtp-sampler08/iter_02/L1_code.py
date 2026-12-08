import threading
import time
from collections import deque
from typing import Optional


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            return self._results.get(job_id)

    def _worker_loop(self):
        while True:
            with self._lock:
                if self._queue:
                    job_id, data = self._queue.popleft()
                else:
                    time.sleep(0.01)
                    continue
            # Simulate processing the job
            result = self._process_job(job_id, data)
            with self._lock:
                self._results[job_id] = result

    def _process_job(self, job_id: str, data: dict) -> dict:
        # Basic processing: return the data with a processed flag
        return {
            "job_id": job_id,
            "data": data,
            "status": "completed"
        }