import threading
import time
from collections import deque
from typing import Dict, Optional, Any

class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, dict] = {}  # job_id -> job data
        self._queue: deque = deque()       # FIFO queue of job_ids
        self._results: Dict[str, Any] = {} # job_id -> result
        self._lock = threading.Lock()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"Job with id '{job_id}' already exists")
            self._jobs[job_id] = data
            self._queue.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            if job_id not in self._jobs:
                return None
            return self._results.get(job_id)

    def _process_next_job(self):
        """Internal method to process the next job in the queue.
           This would be implemented by a worker thread or similar."""
        with self._lock:
            if not self._queue:
                return None
            job_id = self._queue.popleft()
            job_data = self._jobs[job_id]

        # Simulate processing (would be replaced with actual work)
        result = {"processed": True, "data": job_data}

        with self._lock:
            self._results[job_id] = result
        return job_id

# Example usage as described in the prompt:
if __name__ == "__main__":
    queue = JobQueue()
    job_id = queue.add_job("job1", {"task": "process_data"})
    queue._process_next_job()  # Process the job
    result = queue.get_result("job1")
    print(result)  # Output: {'processed': True, 'data': {'task': 'process_data'}}