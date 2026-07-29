from collections import deque
import threading
import time
import uuid

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._processing_thread = threading.Thread(target=self._process_jobs, daemon=True)
        self._processing_thread.start()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id is None:
                job_id = str(uuid.uuid4())
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def _process_jobs(self):
        while True:
            if self._queue:
                with self._lock:
                    if self._queue:
                        job_id, data = self._queue.popleft()

                # Process the job (simulate work)
                result = self._execute_job(data)

                with self._lock:
                    self._results[job_id] = result
            else:
                time.sleep(0.1)

    def _execute_job(self, data: dict) -> dict:
        # Simulate job processing
        return {"job_data": data, "status": "completed", "timestamp": time.time()}