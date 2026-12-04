from collections import deque
import threading


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._processing = False
        self._worker_thread = None

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if not self._queue:
                self._processing = True
                self._worker_thread = threading.Thread(target=self._process_jobs, daemon=True)
                self._worker_thread.start()
            self._queue.append((job_id, data))
        return job_id

    def _process_jobs(self):
        while True:
            with self._lock:
                if not self._queue:
                    self._processing = False
                    break
                job_id, data = self._queue.popleft()

            # Process the job (simulate processing)
            result = {"job_id": job_id, "data": data, "status": "completed"}

            with self._lock:
                self._results[job_id] = result

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)