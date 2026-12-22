import threading
from collections import deque
from typing import Dict, Optional


class JobQueue:
    def __init__(self):
        self._queue: deque = deque()
        self._results: Dict[str, dict] = {}
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._worker_thread: Optional[threading.Thread] = None
        self._running = False

    def _start_worker(self):
        if not self._running:
            self._running = True
            self._worker_thread = threading.Thread(target=self._worker, daemon=True)
            self._worker_thread.start()

    def _worker(self):
        while True:
            with self._condition:
                while not self._queue and self._running:
                    self._condition.wait(timeout=0.1)
                if not self._queue and not self._running:
                    return
                if not self._queue:
                    continue
                job_id, data = self._queue.popleft()
            self._process_job(job_id, data)

    def _process_job(self, job_id: str, data: dict):
        result = {
            "job_id": job_id,
            "data": data,
            "status": "completed",
            "result": data,
        }
        with self._lock:
            self._results[job_id] = result

    def add_job(self, job_id: str, data: dict) -> str:
        self._start_worker()
        with self._condition:
            self._queue.append((job_id, data))
            self._condition.notify()
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def process_next(self) -> bool:
        with self._lock:
            if not self._queue:
                return False
            job_id, data = self._queue.popleft()
        self._process_job(job_id, data)
        return True

    def process_all(self):
        while self.process_next():
            pass

    def stop(self):
        with self._condition:
            self._running = False
            self._condition.notify_all()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=1.0)