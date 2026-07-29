import threading
import time
from collections import deque
from typing import Dict, Optional


class JobQueue:
    def __init__(self):
        self._queue: deque = deque()
        self._results: Dict[str, dict] = {}
        self._lock = threading.Lock()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            job = {"job_id": job_id, "data": data}
            self._queue.append(job)
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            if job_id in self._results:
                # Return a copy so the caller can't modify internal state
                return dict(self._results[job_id])
            return None

    def _process_jobs(self):
        """Internal worker method to process jobs from the queue."""
        while True:
            with self._lock:
                if self._queue:
                    job = self._queue.popleft()
                else:
                    job = None

            if job is not None:
                # Simulate job processing
                result = self._execute_job(job["data"])
                with self._lock:
                    self._results[job["job_id"]] = result

            time.sleep(0.01)  # Prevent busy waiting

    def _execute_job(self, data: dict) -> dict:
        """Override this method to implement actual job execution."""
        return {"status": "completed", "input_data": data}


# Example usage (uncomment to run in a real scenario):
# if __name__ == "__main__":
#     queue = JobQueue()
<|toolargediff|> Agent

Here's the completed solution with example usage:</think>