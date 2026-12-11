import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._thread = None
        self._running = False

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
            if self._thread is None or not self._thread.is_alive():
                self._running = True
                self._thread = threading.Thread(target=self._process_jobs)
                self._thread.start()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            if job_id in self._results:
                return self._results[job_id]
            return None

    def _process_jobs(self):
        while True:
            with self._lock:
                if not self._queue:
                    self._running = False
                    break
                job_id, data = self._queue.popleft()
            # Process the job (simulate processing)
            result = self._process_job(job_id, data)
            with self._lock:
                self._results[job_id] = result

    def _process_job(self, job_id: str, data: dict) -> dict:
        # Basic job processing - in a real implementation, this would do actual work
        return {"job_id": job_id, "status": "completed", "data": data}