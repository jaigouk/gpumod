from collections import deque

class JobQueue:
    def __init__(self):
        # queue stores (job_id, data) tuples for FIFO processing
        self.queue = deque()
        # results stores the final output for each job_id
        self.results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        self.queue.append((job_id, data))
        # Initialize result as None until the job is processed
        self.results[job_id] = None
        return job_id

    def process_jobs(self):
        """Process all jobs currently in the queue in FIFO order."""
        while self.queue:
            job_id, data = self.queue.popleft()
            # Simulate processing logic
            self.results[job_id] = {"status": "completed", "data": data}

    def get_result(self, job_id: str) -> dict | None:
        """Get the result of a completed job by its job_id."""
        return self.results.get(job_id)