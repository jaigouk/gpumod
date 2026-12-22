from collections import deque
import threading
import time

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._worker = threading.Thread(target=self._process_loop, daemon=True)
        self._worker.start()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._condition:
            self._queue.append((job_id, data))
            self._condition.notify()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def _process_loop(self):
        while True:
            with self._condition:
                while not self._queue:
                    self._condition.wait()
                job_id, data = self._queue.popleft()
            time.sleep(0.1)
            result = {
                "job_id": job_id,
                "data": data,
                "status": "completed"
            }
            with self._lock:
                self._results[job_id] = result