import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._processing = False
        self._thread = None
        self._start_worker()

    def _start_worker(self):
        self._processing = True
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self):
        while self._processing:
            with self._lock:
                if self._queue:
                    job_id, data = self._queue.popleft()
                else:
                    continue
            # Process the job (simulate processing)
            result = self._process_job(job_id, data)
            with self._lock:
                self._results[job_id] = result

    def _process_job(self, job_id: str, data: dict) -> dict:
        # Simulate job processing; in a real implementation, this would do actual work
        return {"job_id": job_id, "status": "completed", "data": data}

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def stop(self):
        self._processing = False
        if self._thread:
            self._thread.join()