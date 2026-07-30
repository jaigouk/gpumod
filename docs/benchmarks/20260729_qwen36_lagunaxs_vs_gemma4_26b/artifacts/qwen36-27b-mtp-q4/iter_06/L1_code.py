import queue
import threading

class JobQueue:
    def __init__(self):
        self._queue = queue.Queue()
        self._results = {}
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._process_jobs, daemon=True)
        self._worker.start()

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.put((job_id, data))
        return job_id

    def _process_jobs(self):
        while True:
            job_id, data = self._queue.get()
            result = {"status": "completed", "data": data}
            with self._lock:
                self._results[job_id] = result
            self._queue.task_done()

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)