from collections import deque

class JobQueue:
    def __init__(self):
        # Using a deque to maintain FIFO order for the pending jobs
        self.queue = deque()
        # Dictionary to store results of completed jobs
        self.results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        self.queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Get the result of a completed job, return None if not finished."""
        return self.results.get(job_id)

    def process_jobs(self):
        """
        Helper method to process all jobs in the queue. 
        Included to allow the provided example usage to function.
        """
        while self.queue:
            job_id, data = self.queue.popleft()
            # Simulate processing logic
            self.results[job_id] = {"status": "completed", "data": data}