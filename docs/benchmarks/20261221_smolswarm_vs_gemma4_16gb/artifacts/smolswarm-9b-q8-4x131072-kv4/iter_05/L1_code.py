import uuid
from collections import deque
from typing import Dict, Optional


class JobQueue:
    def __init__(self):
        self._queue: deque = deque()
        self._results: dict = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append({"id": job_id, "data": data})
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        return self._results.get(job_id)

# Example processing simulation
# In a real implementation, you would process jobs inside a worker thread/pool
def process_jobs(queue: JobQueue):
    while queue._queue:
        job = queue._queue.popleft()
        job_id = job["id"]
        data = job["data"]

        # Simulate processing
        # result = some_function(data)
        result = {"status": "completed", "input": data}

        queue._results[job_id] = result

# Usage example
if __name__ == "__main__":
    queue = JobQueue()
    job_id = queue.add_job("job1", {"task": "process_data"})
    # process_jobs(queue)  # Uncomment to process
    result = queue.get_result("job1")  # Returns None before processing
    print(result)