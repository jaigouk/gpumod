import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._worker_thread = None
        self._running = False

    def _worker(self):
        while True:
            with self._condition:
                while not self._queue and self._running:
                    self._condition.wait()
                if not self._running and not self._queue:
                    break
                job_id, data = self._queue.popleft()
            # Process the job (simulated)
            result = self._process_job(data)
            with self._condition:
                self._results[job_id] = result
                self._condition.notify_all()

    def _process_job(self, data):
        # Simulate processing by returning the data as result
        return {"status": "completed", "data": data}

    def add_job(self, job_id: str, data: dict) -> str:
        with self._condition:
            if self._worker_thread is None or not self._running:
                self._running = True
                self._worker_thread = threading.Thread(target=self._worker, daemon=True)
                self._worker_thread.start()
            self._queue.append((job_id, data))
            self._condition.notify()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def shutdown(self):
        with self._condition:
            self._running = False
            self._condition.notify_all()
        if self._worker_thread:
            self._worker_thread.join()