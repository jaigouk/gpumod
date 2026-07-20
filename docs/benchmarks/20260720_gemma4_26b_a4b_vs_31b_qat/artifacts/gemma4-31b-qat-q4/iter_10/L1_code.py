import queue
import threading
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        self._queue = queue.Queue()
        self._results: Dict[str, dict] = {}
        self._worker = threading.Thread(target=self._process_jobs, daemon=True)
        self._worker.start()

    def _process_jobs(self):
        while True:
            job_id, data = self._queue.get()
            try:
                # Simulate job processing
                result = {"status": "completed", "output": f"Processed {data}"}
                self._results[job_id] = result
            finally:
                self._queue.task_done()

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.put((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        return self._results.get(job_id)