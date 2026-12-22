from collections import deque
from threading import Lock, Thread
import queue
import copy


class JobQueue:
    def __init__(self):
        self._queue = queue.Queue()
        self._jobs = {}
        self._results = {}
        self._lock = Lock()
        self._worker = Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._jobs[job_id] = copy.deepcopy(data)
            self._results.pop(job_id, None)
        self._queue.put((job_id, copy.deepcopy(data)))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            result = self._results.get(job_id)
            return copy.deepcopy(result) if result is not None else None

    def _worker_loop(self):
        while True:
            job_id, data = self._queue.get()
            try:
                result = self._process(job_id, data)
                with self._lock:
                    self._results[job_id] = result
            finally:
                self._queue.task_done()

    def _process(self, job_id: str, data: dict) -> dict:
        return copy.deepcopy(data)