from collections import deque

class JobQueue:
    def __init__(self):
        # Use a deque to maintain FIFO order for jobs to be processed
        self.queue = deque()
        # Dictionary to store results of completed jobs
        self.results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its unique job_id."""
        self.queue.append((job_id, data))
        return job_id

    def process_jobs(self):
        """
        Processes all jobs in the queue in FIFO order.
        This method is included to facilitate the 'processing' requirement.
        """
        while self.queue:
            job_id, data = self.queue.popleft()
            # Simulate processing logic here
            # For demonstration, we store a dummy result
            self.results[job_id] = {"status": "completed", "data": data}

    def get_result(self, job_id: str) -> dict | None:
        """Get the result of a completed job by its job_id."""
        return self.results.get(job_id)