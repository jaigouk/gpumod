import threading
from queue import Queue
from typing import dict, Optional

class JobQueue:
    def __init__(self):
        self._queue = Queue()
        self._results = {}
        self._worker_thread = threading.Thread(target=self._process_jobs, daemon=True)
        self._worker_thread.start()

    def _process_jobs(self):
        while True:
            job_id, data = self._queue.get()
            try:
                # Simulate processing the job
                # In a real scenario, a worker function would be called here
                result = {"status": "completed", "processed_data": data}
                self._results[job_id] = result
            finally:
                self._queue.task_done()

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.put((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        return self._results.get(job_id)