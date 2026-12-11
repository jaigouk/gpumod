import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._worker_thread = threading.Thread(target=self._process_jobs, daemon=True)
        self._worker_thread.start()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
            self._condition.notify()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def _process_jobs(self):
        while not self._stop_event.is_set():
            with self._condition:
                while not self._queue and not self._stop_event.is_set():
                    self._condition.wait(timeout=0.1)
                if self._stop_event.is_set() and not self._queue:
                    break
                if self._queue:
                    job_id, data = self._queue.popleft()
            # Process the job (simulate processing by just storing the result)
            result = {"status": "completed", "job_id": job_id, "data": data}
            with self._lock:
                self._results[job_id] = result

    def stop(self):
        self._stop_event.set()
        with self._condition:
            self._condition.notify_all()
        if self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)

    def __del__(self):
        self.stop()