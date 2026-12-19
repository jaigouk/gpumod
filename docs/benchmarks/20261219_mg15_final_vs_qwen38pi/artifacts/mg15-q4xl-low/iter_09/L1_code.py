from collections import deque
from threading import Thread, Lock, Condition


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = Lock()
        self._condition = Condition(self._lock)
        self._worker = Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._condition:
            self._queue.append((job_id, data))
            self._condition.notify()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            result = self._results.get(job_id)
            return dict(result) if result is not None else None

    def process_next(self) -> bool:
        with self._lock:
            if not self._queue:
                return False
            job_id, data = self._queue.popleft()
        self._process_job(job_id, data)
        return True

    def process_all(self) -> None:
        while self.process_next():
            pass

    def _process_job(self, job_id: str, data: dict) -> None:
        result = {
            "job_id": job_id,
            "data": data,
            "status": "completed",
        }
        with self._lock:
            self._results[job_id] = result

    def _worker_loop(self) -> None:
        while True:
            with self._condition:
                while not self._queue:
                    self._condition.wait()
                job_id, data = self._queue.popleft()
            self._process_job(job_id, data)