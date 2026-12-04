import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def _worker(self):
        while True:
            with self._lock:
                if not self._queue:
                    # Wait for new jobs
                    continue
                job_id, data = self._queue.popleft()
            # Process the job (simulate processing by returning the data as result)
            result = {"status": "completed", "data": data}
            with self._lock:
                self._results[job_id] = result