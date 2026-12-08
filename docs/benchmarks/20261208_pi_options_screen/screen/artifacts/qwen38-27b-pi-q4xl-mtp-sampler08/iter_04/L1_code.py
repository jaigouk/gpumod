import threading
from collections import deque, OrderedDict
from typing import Dict, Optional


class JobQueue:
    def __init__(self):
        self._jobs: deque = deque()
        self._results: Dict[str, dict] = {}
        self._lock = threading.Lock()
        self._processed: set = set()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._jobs.append((job_id, data))
        return job_id

    def process_next(self) -> Optional[dict]:
        """Process the next job in the queue and store its result."""
        with self._lock:
            if not self._jobs:
                return None
            job_id, data = self._jobs.popleft()
            # Simulate processing: in a real scenario, this would execute the task
            # For this basic implementation, we store a simple result
            result = {"job_id": job_id, "data": data, "status": "completed"}
            self._results[job_id] = result
            self._processed.add(job_id)
            return result

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            return self._results.get(job_id)

    def is_empty(self) -> bool:
        with self._lock:
            return len(self._jobs) == 0

    def size(self) -> int:
        with self._lock:
            return len(self._jobs)