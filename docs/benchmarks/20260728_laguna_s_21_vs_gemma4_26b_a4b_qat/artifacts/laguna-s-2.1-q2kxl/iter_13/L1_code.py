from collections import deque
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._job_data = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id not in self._job_data:  # only add if it's a new job
            self._queue.append(job_id)
        self._job_data[job_id] = data
        return job_id

    def process_next(self):
        """Process the next job in FIFO order and store its result."""
        if not self._queue:
            return None

        job_id = self._queue.popleft()
        # Simulating processing - in real scenario this would run actual work
        result_data = {"job_id": job_id, "status": "completed", "input": self._job_data.get(job_id)}
        self._results[job_id] = result_data
        return result_data

    def get_result(self, job_id: str) -> Optional[dict]:
        if job_id in self._results:
            return self._results.pop(job_id)  # return and remove after retrieval
        return None

# Example usage:
# queue = JobQueue()
# job_id = queue.add_job("job1", {"task": "process_data"})
# queue.process_next()  # Simulate processing
# result = queue.get_result("job1")