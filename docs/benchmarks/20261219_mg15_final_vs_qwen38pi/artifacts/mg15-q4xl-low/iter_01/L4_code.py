import threading
from typing import Any, Callable, Optional, Dict


class JobQueue:
    def __init__(self):
        self.jobs: Dict[Any, Any] = {}
        self.results: Dict[Any, Any] = {}
        # Single lock protecting both dicts. Use RLock if you
        # later need re-entrant access from the same thread.
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor: Callable[[Any], Any]) -> bool:
        # Atomically claim the job: check existence and remove it
        # in one critical section. Only one thread can win.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process outside the lock so other jobs can proceed
        # concurrently and the lock is not held during user code.
        try:
            result = processor(data)
        except Exception:
            # Optionally: restore the job or record failure here
            # under the lock if you want retry semantics.
            raise

        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)