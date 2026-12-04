import queue
import threading

class JobQueue:
    def __init__(self):
        self._queue = queue.Queue()
        self._results = {}
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._process, daemon=True)
        self._worker.start()

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.put({"job_id": job_id, "data": data})
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)

    def _process(self):
        while True:
            job = self._queue.get()
            job_id = job["job_id"]
            self._results[job_id] = {"status": "completed", "data": job["data"]}
            self._queue.task_done()