import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._worker_thread = None
        self._stop_event = threading.Event()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
            self._condition.notify()
            if self._worker_thread is None or not self._worker_thread.is_alive():
                self._stop_event.clear()
                self._worker_thread = threading.Thread(target=self._process_jobs, daemon=True)
                self._worker_thread.start()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def _process_jobs(self):
        while not self._stop_event.is_set():
            with self._condition:
                if not self._queue:
                    # Wait for a new job or stop event
                    self._condition.wait()
                    if self._stop_event.is_set():
                        break
                job_id, data = self._queue.popleft()

            # Process the job (simulate processing)
            result = self._process_job(job_id, data)

            with self._lock:
                self._results[job_id] = result

    def _process_job(self, job_id: str, data: dict) -> dict:
        # Simulate job processing; in a real implementation, this would do actual work
        return {
            "job_id": job_id,
            "status": "completed",
            "data": data,
        }

    def shutdown(self):
        with self._condition:
            self._stop_event.set()
            self._condition.notify_all()