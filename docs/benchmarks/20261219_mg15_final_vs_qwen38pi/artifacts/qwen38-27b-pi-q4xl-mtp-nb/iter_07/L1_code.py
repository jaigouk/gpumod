import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker_thread = None

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if not self._worker_thread or not self._worker_thread.is_alive():
                self._start_worker()
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str):
        with self._lock:
            return self._results.get(job_id)

    def _start_worker(self):
        self._stop_event.clear()
        self._worker_thread = threading.Thread(target=self._process_jobs, daemon=True)
        self._worker_thread.start()

    def _process_jobs(self):
        while not self._stop_event.is_set():
            with self._lock:
                if self._queue:
                    job_id, data = self._queue.popleft()
                else:
                    break
            # Process the job (simulate processing)
            result = self._process(job_id, data)
            with self._lock:
                self._results[job_id] = result

    def _process(self, job_id: str, data: dict) -> dict:
        # Basic processing: return the data as result
        return {"job_id": job_id, "status": "completed", "data": data}