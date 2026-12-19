from collections import deque
from threading import Condition, Thread
import time


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self.queue = self._queue
        self._results = {}
        self.results = self._results
        self._condition = Condition()
        self._worker = Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._condition:
            self._queue.append((job_id, data))
            self._condition.notify()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._condition:
            return self._results.get(job_id)

    def process_next(self) -> bool:
        with self._condition:
            if not self._queue:
                return False
            job_id, data = self._queue.popleft()
        result = self._process_job(job_id, data)
        with self._condition:
            self._results[job_id] = result
        return True

    def process_jobs(self) -> None:
        while self.process_next():
            pass

    def process_all(self) -> None:
        self.process_jobs()

    def _process_job(self, job_id: str, data: dict) -> dict:
        time.sleep(0.01)
        return {"job_id": job_id, "status": "completed", "data": data}

    def _worker_loop(self) -> None:
        while True:
            with self._condition:
                while not self._queue:
                    self._condition.wait()
            self.process_next()

    def __len__(self) -> int:
        with self._condition:
            return len(self._queue)