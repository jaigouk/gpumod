import threading
import queue


class JobQueue:
    def __init__(self):
        self._queue = queue.Queue()
        self._results = {}
        self._jobs = {}
        self._lock = threading.Lock()
        self._worker_thread = threading.Thread(target=self._worker, daemon=True)
        self._worker_thread.start()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id not in self._jobs:
                self._jobs[job_id] = data
        self._queue.put((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def _worker(self):
        while True:
            job_id, data = self._queue.get()
            try:
                result = {
                    "job_id": job_id,
                    "status": "completed",
                    "data": data,
                }
                with self._lock:
                    self._results[job_id] = result
            finally:
                self._queue.task_done()

    def process_next(self) -> dict | None:
        try:
            job_id, data = self._queue.get_nowait()
        except queue.Empty:
            return None
        result = {
            "job_id": job_id,
            "status": "completed",
            "data": data,
        }
        with self._lock:
            self._results[job_id] = result
        self._queue.task_done()
        return result

    def process_all(self) -> None:
        while self.process_next() is not None:
            pass