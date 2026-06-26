import threading
from collections import deque
from typing import Dict, Optional


class JobQueue:
    def __init__(self):
        self._queue: deque = deque()
        self._results: Dict[str, dict] = {}
        self._lock = threading.Lock()
        self._processed: set = set()
        self._worker_thread = threading.Thread(target=self._worker, daemon=True)
        self._worker_thread.start()

    def _worker(self):
        while True:
            with self._lock:
                job = self._queue.popleft() if self._queue else None
                if job is None:
                    break
            if job:
                job_id, data = job
                self._process_job(job_id, data)

    def _process_job(self, job_id: str, data: dict) -> None:
        # Simulate job processing
        result = {"job_id": job_id, "status": "completed", "data": data}
        with self._lock:
            self._results[job_id] = result
            self._processed.add(job_id)

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            return self._results.get(job_id)