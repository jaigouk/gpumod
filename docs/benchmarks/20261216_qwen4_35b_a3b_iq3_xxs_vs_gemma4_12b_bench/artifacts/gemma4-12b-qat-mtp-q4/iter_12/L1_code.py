from collections import deque

class JobQueue:
    def __init__(self):
        # deque provides O(1) append and popleft for FIFO behavior
        self.queue = deque()
        # Dictionary to store results indexed by job_id
        self.results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its unique ID."""
        self.queue.append({"job_id": job_id, "data": data})
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Retrieve the result of a completed job by its ID."""
        return self.results.get(job_id)

    def complete_job(self, job_id: str, result: dict):
        """Helper method to mark a job as completed with a result."""
        self.results[job_id] = result