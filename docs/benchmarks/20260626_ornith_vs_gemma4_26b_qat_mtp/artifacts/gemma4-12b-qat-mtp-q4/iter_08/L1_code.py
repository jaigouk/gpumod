from collections import deque

class JobQueue:
    def __init__(self):
        self.queue = deque()
        self.results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its ID."""
        self.queue.append({"id": job_id, "data": data})
        return job_id

    def process_jobs(self):
        """
        Process all jobs currently in the queue in FIFO order.
        This method handles the actual execution of tasks.
        """
        while self.queue:
            job = self.queue.popleft()
            job_id = job["id"]
            data = job["data"]

            # Simulate processing logic
            self.results[job_id] = {"status": "completed", "data": data}

    def get_result(self, job_id: str) -> dict | None:
        """Retrieve the result of a completed job by its ID."""
        return self.results.get(job_id)