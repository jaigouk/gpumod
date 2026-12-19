from collections import deque
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        self.queue = deque()
        self.results: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return the job_id."""
        self.queue.append({"job_id": job_id, "data": data})
        return job_id

    def process_next(self) -> None:
        """Process the next job in the FIFO queue."""
        if self.queue:
            job = self.queue.popleft()
            job_id = job["job_id"]
            data = job["data"]

            # Simulate processing logic
            self.results[job_id] = {"status": "completed", "result": data}

    def get_result(self, job_id: str) -> Optional[dict]:
        """Get the result of a completed job."""
        return self.results.get(job_id)

# Example usage:
if __name__ == "__main__":
    queue = JobQueue()
    job_id = queue.add_job("job1", {"task": "process_data"})

    # Simulate processing
    queue.process_next()

    result = queue.get_result("job1")
    print(result)