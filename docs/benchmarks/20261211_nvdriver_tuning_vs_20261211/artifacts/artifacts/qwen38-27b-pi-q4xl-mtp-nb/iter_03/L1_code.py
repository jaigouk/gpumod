import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._workers = []
        self._shutdown = False

    def add_job(self, job_id: str, data: dict) -> str:
        with self._condition:
            self._queue.append((job_id, data))
            self._condition.notify()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def _process_job(self, job_id: str, data: dict):
        # Basic processing: just store the result as-is for demonstration
        result = {"status": "completed", "data": data}
        with self._lock:
            self._results[job_id] = result

    def start_workers(self, num_workers: int = 1):
        """Start background workers to process jobs."""
        for _ in range(num_workers):
            worker = threading.Thread(target=self._worker_loop, daemon=True)
            worker.start()
            self._workers.append(worker)

    def _worker_loop(self):
        while not self._shutdown:
            with self._condition:
                while not self._queue and not self._shutdown:
                    self._condition.wait()
                if self._shutdown:
                    break
                job_id, data = self._queue.popleft()
            self._process_job(job_id, data)

    def shutdown(self):
        with self._condition:
            self._shutdown = True
            self._condition.notify_all()
        for worker in self._workers:
            worker.join()