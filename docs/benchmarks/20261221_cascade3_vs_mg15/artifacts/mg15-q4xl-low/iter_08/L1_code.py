import queue
import threading
from collections import OrderedDict


class JobQueue:
    def __init__(self):
        self._queue = queue.Queue()
        self._jobs = OrderedDict()
        self._results = {}
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._jobs[job_id] = data
        self._queue.put((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def process_next(self) -> bool:
        try:
            job_id, data = self._queue.get_nowait()
        except queue.Empty:
            return False
        self._process(job_id, data)
        self._queue.task_done()
        return True

    def process_all(self) -> None:
        while self.process_next():
            pass

    def _process(self, job_id: str, data: dict) -> None:
        result = {
            "job_id": job_id,
            "data": data,
            "status": "completed",
            "result": data,
        }
        with self._lock:
            self._jobs.pop(job_id, None)
            self._results[job_id] = result

    def _worker_loop(self) -> None:
        while True:
            job_id, data = self._queue.get()
            try:
                self._process(job_id, data)
            finally:
                self._queue.task_done()