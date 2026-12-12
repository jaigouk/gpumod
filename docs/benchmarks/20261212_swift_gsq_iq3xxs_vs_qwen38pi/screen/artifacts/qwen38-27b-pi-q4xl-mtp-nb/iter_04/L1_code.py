import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._processing = False
        self._thread = None
        self._shutdown_event = threading.Event()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
            if not self._processing and not self._shutdown_event.is_set():
                self._processing = True
                self._thread = threading.Thread(target=self._process_jobs, daemon=True)
                self._thread.start()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def _process_jobs(self):
        while True:
            with self._lock:
                if not self._queue:
                    self._processing = False
                    break
                job_id, data = self._queue.popleft()

            # Process the job (simulate processing by just storing a result)
            result = {"job_id": job_id, "status": "completed", "data": data}

            with self._lock:
                self._results[job_id] = result