import threading
from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._not_empty = threading.Event()
        self._worker = threading.Thread(target=self._process_jobs, daemon=True)
        self._worker.start()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
        self._not_empty.set()
        return job_id

    def _process_jobs(self):
        while True:
            self._not_empty.wait()
            with self._lock:
                if self._queue:
                    job_id, data = self._queue.popleft()
                    if not self._queue:
                        self._not_empty.clear()
                else:
                    continue
            result = {"status": "completed", "input": data}
            with self._lock:
                self._results[job_id] = result

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)