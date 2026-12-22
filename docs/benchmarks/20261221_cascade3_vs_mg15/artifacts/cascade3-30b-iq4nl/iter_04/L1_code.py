import threading
from queue import Queue, Empty
from typing import Optional

class JobQueue:
    def __init__(self):
        self._queue = Queue()
        self._results = {}
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.put((job_id, data))
        return job_id

    def _run(self):
        while True:
            try:
                job_id, data = self._queue.get(timeout=0.1)
                result = {"status": "completed", "payload": data}
                with self._lock:
                    self._results[job_id] = result
            except Empty:
                continue
            finally:
                self._queue.task_done()

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            return self._results.get(job_id)