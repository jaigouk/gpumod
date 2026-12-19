import queue
import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._pending = set()
        self._lock = threading.Lock()
        self._worker_queue = queue.Queue()
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def add_job(self, job_id: str, data: dict) -> str:
        job = {"job_id": job_id, "data": data}
        with self._lock:
            self._queue.append(job)
            self._pending.add(job_id)
        self._worker_queue.put(job)
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            result = self._results.get(job_id)
            return dict(result) if result is not None else None

    def _worker_loop(self):
        while True:
            job = self._worker_queue.get()
            try:
                self._process(job)
            finally:
                self._worker_queue.task_done()

    def _process(self, job: dict):
        with self._lock:
            if self._queue and self._queue[0] is job:
                self._queue.popleft()
            else:
                try:
                    self._queue.remove(job)
                except ValueError:
                    pass
            self._pending.discard(job["job_id"])
            self._results[job["job_id"]] = {
                "job_id": job["job_id"],
                "data": job["data"],
                "status": "completed",
            }

    def process_next(self) -> dict | None:
        with self._lock:
            if not self._queue:
                return None
            job = self._queue.popleft()
        self._process(job)
        return self.get_result(job["job_id"])

    def process_all(self) -> None:
        while self._queue:
            self.process_next()