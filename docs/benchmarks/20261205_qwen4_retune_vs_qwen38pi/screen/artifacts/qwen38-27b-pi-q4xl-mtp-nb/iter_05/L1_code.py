import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._processing = False
        self._worker_thread = None

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._results:
                raise ValueError(f"Job ID '{job_id}' already exists")
            self._queue.append((job_id, data))
            if not self._processing:
                self._processing = True
                self._worker_thread = threading.Thread(target=self._process_jobs, daemon=True)
                self._worker_thread.start()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            while job_id not in self._results:
                if not self._queue and not self._processing:
                    break
                self._condition.wait(timeout=0.1)
            return self._results.get(job_id)

    def _process_jobs(self):
        while True:
            with self._lock:
                if not self._queue:
                    self._processing = False
                    self._condition.notify_all()
                    break
                job_id, data = self._queue.popleft()
            # Simulate processing the job
            result = {"job_id": job_id, "status": "completed", "data": data}
            with self._lock:
                self._results[job_id] = result
                self._condition.notify_all()

    def wait_for_completion(self):
        with self._lock:
            while self._queue or self._processing:
                self._condition.wait(timeout=0.1)