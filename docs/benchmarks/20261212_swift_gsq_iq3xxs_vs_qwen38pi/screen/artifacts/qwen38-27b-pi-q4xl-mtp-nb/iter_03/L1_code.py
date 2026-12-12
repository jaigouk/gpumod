import threading
from collections import deque


class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._lock:
            self._queue.append((job_id, data))
            # Process the job immediately for simplicity in this basic implementation
            self._process_next()
        return job_id

    def _process_next(self):
        """Process the next job in the queue."""
        if not self._queue:
            return

        job_id, data = self._queue.popleft()

        # Simulate processing - in a real implementation, this would do actual work
        # For now, we'll just store a simple result based on the input data
        result = {
            "job_id": job_id,
            "status": "completed",
            "input": data,
            "output": self._execute_job(data)
        }

        with self._lock:
            self._results[job_id] = result

    def _execute_job(self, data: dict) -> dict:
        """Execute the job and return output."""
        # Basic execution - just echo back the task info
        if "task" in data:
            return {"task": data["task"], "status": "done"}
        return {}

    def get_result(self, job_id: str) -> dict | None:
        with self._lock:
            return self._results.get(job_id)