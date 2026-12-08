from collections import deque
import threading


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
                self._thread = threading.Thread(target=self._process_jobs, daemon=True)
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
                    self._processing = False
                    break
                job_id, data = self._queue.popleft()
            # Simulate processing the job
            result = self._execute_job(data)
            with self._lock:
                self._results[job_id] = result

    def _execute_job(self, data: dict) -> dict:
        # Basic execution: return the data as the result
        return {"status": "completed", "data": data}