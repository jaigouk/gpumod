import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def _worker_loop(self):
        while not self._stop_event.is_set():
            with self._lock:
                if not self._queue:
                    job = None
                else:
                    job = self._queue.popleft()
            if job is None:
                self._stop_event.wait(0.01)
                continue
            job_id, data = job
            result = {
                "job_id": job_id,
                "data": data,
                "status": "completed",
            }
            with self._lock:
                self._results[job_id] = result

    def process_next(self) -> bool:
        with self._lock:
            if not self._queue:
                return False
            job_id, data = self._queue.popleft()
        with self._lock:
            self._results[job_id] = {
                "job_id": job_id,
                "data": data,
                "status": "completed",
            }
        return True

    def process_all(self) -> None:
        while self.process_next():
            pass

    def shutdown(self) -> None:
        self._stop_event.set()
        self._worker.join(timeout=1.0)