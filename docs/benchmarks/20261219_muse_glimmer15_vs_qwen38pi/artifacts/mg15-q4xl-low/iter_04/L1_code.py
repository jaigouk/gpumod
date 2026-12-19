from collections import deque
import threading


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._shutdown = False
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
                while not self._queue and not self._shutdown:
                    self._condition.wait()
                if self._shutdown and not self._queue:
                    return
                job_id, data = self._queue.popleft()
            self._results[job_id] = {
                "job_id": job_id,
                "data": data,
                "status": "completed",
            }

    def process_all(self):
        with self._lock:
            while self._queue:
                job_id, data = self._queue.popleft()
                self._results[job_id] = {
                    "job_id": job_id,
                    "data": data,
                    "status": "completed",
                }

    def stop(self):
        with self._condition:
            self._shutdown = True
            self._condition.notify_all()