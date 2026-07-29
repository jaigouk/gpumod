import threading
import time
from collections import deque
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results: Dict[str, dict] = {}
        self._lock = threading.Lock()
        self._processing_thread = None
        self._running = False

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))

        # Start processing thread if not running
        if not self._running:
            self._start_processing()

        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            return self._results.get(job_id)

    def _process_jobs(self):
        while True:
            job_item = None
            with self._lock:
                if not self._queue:
                    break
                job_item = self._queue.popleft()

            if job_item:
                job_id, data = job_item
                # Simulate job processing
                result = {"status": "completed", "data": data}
                with self._lock:
                    self._results[job_id] = result

    def _start_processing(self):
        if not self._running:
            self._running = True
            # Process existing jobs immediately in this implementation
            self._process_jobs()
            self._running = False