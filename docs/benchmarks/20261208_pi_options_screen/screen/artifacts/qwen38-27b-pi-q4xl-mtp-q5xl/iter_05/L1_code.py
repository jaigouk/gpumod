import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._processing = False
        self._thread = None

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
            if not self._processing:
                self._processing = True
                self._thread = threading.Thread(target=self._process_queue, daemon=True)
                self._thread.start()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            if job_id in self._results:
                return self._results[job_id]
            return None

    def _process_queue(self):
        while True:
            with self._lock:
                if not self._queue:
                    self._processing = False
                    break
                job_id, data = self._queue.popleft()

            # Process the job (simulate processing by just storing a result)
            result = {"job_id": job_id, "data": data, "status": "completed"}

            with self._lock:
                self._results[job_id] = result