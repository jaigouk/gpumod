import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._worker_thread = threading.Thread(target=self._worker, daemon=True)
        self._worker_thread.start()

    def _worker(self):
        while not self._stop_event.is_set():
            with self._condition:
                while not self._queue and not self._stop_event.is_set():
                    self._condition.wait(timeout=0.1)
                if self._stop_event.is_set():
                    break
                job_id, data = self._queue.popleft()
            # Process the job (simulate processing)
            result = self._process_job(job_id, data)
            with self._lock:
                self._results[job_id] = result

    def _process_job(self, job_id: str, data: dict) -> dict:
        """Simulate job processing and return a result."""
        # In a real implementation, this would do actual work
        # For now, return a simple result structure
        return {
            "job_id": job_id,
            "status": "completed",
            "input_data": data,
            "output": None  # Placeholder for actual processing result
        }

    def add_job(self, job_id: str, data: dict) -> str:
        with self._condition:
            self._queue.append((job_id, data))
            self._condition.notify()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def shutdown(self):
        """Stop the worker thread."""
        self._stop_event.set()
        with self._condition:
            self._condition.notify_all()
        self._worker_thread.join(timeout=1.0)

    def __del__(self):
        self.shutdown()