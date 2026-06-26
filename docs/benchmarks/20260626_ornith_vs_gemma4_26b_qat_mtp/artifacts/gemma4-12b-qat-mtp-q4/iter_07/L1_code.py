import threading
import time
from collections import deque
from typing import Dict

class JobQueue:
    def __init__(self):
        self.queue = deque()
        self.results: Dict[str, dict] = {}
        self.lock = threading.Lock()

        # Background worker to process jobs in FIFO order
        self.worker_thread = threading.Thread(target=self._process_jobs, daemon=True)
        self.worker_thread.start()

    def add_job(self, job_id: str, data: dict) -> str:
        with self.lock:
            self.queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        with self.lock:
            return self.results.get(job_id)

    def _process_jobs(self):
        while True:
            job_id, data = None, None
            with self.lock:
                if self.queue:
                    job_id, data = self.queue.popleft()

            if job_id:
                # Simulate job processing logic
                time.sleep(0.1) 
                with self.lock:
                    self.results[job_id] = {"status": "completed", "data": data}
            else:
                # Sleep briefly to prevent busy-waiting
                time.sleep(0.1)