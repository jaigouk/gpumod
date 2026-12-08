import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._processing = False
        self._thread = None
        self._stop_event = threading.Event()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if not self._queue:
                self._start_processing()
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def _start_processing(self):
        if not self._processing:
            self._processing = True
            self._thread = threading.Thread(target=self._process_jobs, daemon=True)
            self._thread.start()

    def _process_jobs(self):
        while not self._stop_event.is_set():
            with self._lock:
                if self._queue:
                    job_id, data = self._queue.popleft()
                else:
                    break
            # Process the job (simulated processing)
            result = self._execute_job(job_id, data)
            with self._lock:
                self._results[job_id] = result
        self._processing = False

    def _execute_job(self, job_id: str, data: dict) -> dict:
        # Simulate processing by returning a result based on the input data
        return {
            "job_id": job_id,
            "status": "completed",
            "data": data
        }

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join()

    def __del__(self):
        self.stop()