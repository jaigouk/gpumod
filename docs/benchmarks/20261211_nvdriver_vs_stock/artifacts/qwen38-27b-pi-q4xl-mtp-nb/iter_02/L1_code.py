import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
            self._condition.notify_all()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            if job_id in self._results:
                return self._results[job_id]
            return None

    def process_next_job(self):
        """Process the next job in the queue (FIFO)."""
        with self._condition:
            while not self._queue:
                self._condition.wait()
            job_id, data = self._queue.popleft()
            # Process the job (simulated by storing a result)
            result = {"job_id": job_id, "data": data, "status": "completed"}
            self._results[job_id] = result
        return result

    def start_worker(self):
        """Start a background worker thread to process jobs."""
        def worker():
            while True:
                try:
                    with self._condition:
                        while not self._queue:
                            self._condition.wait()
                        job_id, data = self._queue.popleft()
                    # Process the job
                    result = {"job_id": job_id, "data": data, "status": "completed"}
                    with self._lock:
                        self._results[job_id] = result
                except Exception:
                    pass

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        return thread