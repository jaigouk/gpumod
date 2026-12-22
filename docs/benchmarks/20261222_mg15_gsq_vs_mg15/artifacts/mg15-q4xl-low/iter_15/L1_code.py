from collections import deque
from threading import Thread, Lock
import queue as queue_module


class JobQueue:
    def __init__(self):
        self._jobs = deque()
        self._results = {}
        self._lock = Lock()
        self._worker = None
        self._running = False

    def _start_worker(self):
        if self._running:
            return
        self._running = True
        self._worker = Thread(target=self._process_loop, daemon=True)
        self._worker.start()

    def _process_loop(self):
        while True:
            with self._lock:
                if not self._jobs:
                    self._running = False
                    return
                job_id, data = self._jobs.popleft()
            result = self._process_job(job_id, data)
            with self._lock:
                self._results[job_id] = result

    def _process_job(self, job_id: str, data: dict) -> dict:
        return {
            "job_id": job_id,
            "status": "completed",
            "data": data,
            "result": data,
        }

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._jobs.append((job_id, data))
        self._start_worker()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def process_next(self) -> dict | None:
        with self._lock:
            if not self._jobs:
                return None
            job_id, data = self._jobs.popleft()
        result = self._process_job(job_id, data)
        with self._lock:
            self._results[job_id] = result
        return result

    def process_all(self) -> list[dict]:
        results = []
        while True:
            result = self.process_next()
            if result is None:
                break
            results.append(result)
        return results