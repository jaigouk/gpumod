import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._processing = False
        self._worker_thread = None
        self._start_worker()

    def _start_worker(self):
        self._processing = True
        self._worker_thread = threading.Thread(target=self._process_jobs, daemon=True)
        self._worker_thread.start()

    def _process_jobs(self):
        while self._processing:
            with self._lock:
                if self._queue:
                    job_id, data = self._queue.popleft()
                else:
                    # Wait a bit to avoid busy waiting
                    import time
                    time.sleep(0.01)
                    continue

            # Process the job (simulated processing)
            result = {"job_id": job_id, "status": "completed", "data": data}
            with self._lock:
                self._results[job_id] = result

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._results:
                raise ValueError(f"Job ID '{job_id}' already exists")
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def stop(self):
        self._processing = False
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)