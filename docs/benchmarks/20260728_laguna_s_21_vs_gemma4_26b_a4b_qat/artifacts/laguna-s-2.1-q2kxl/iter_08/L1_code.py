class JobQueue:
    def __init__(self):
        self.queue = []  # Stores jobs as (job_id, data) tuples
        self.results = {}  # Stores completed job results

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue. Returns the job_id."""
        if job_id in self.results or any(job_id == queued_id for queued_id, _ in self.queue):
            raise ValueError(f"Job ID '{job_id}' already exists.")

        self.queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Get the result of a completed job. Returns None if not found."""
        return self.results.get(job_id)

    def process_next_job(self) -> tuple[str, dict] | None:
        """Process the next job in FIFO order. Returns (job_id, data) or None if queue is empty."""
        if not self.queue:
            return None

        job_id, data = self.queue.pop(0)  # Pop from front for FIFO behavior

        # Simulate processing (in real implementation this would do actual work)
        result_data = {"status": "completed", "input_data": data}

        # Store the result
        self.results[job_id] = result_data

        return job_id, data

# Example usage:
if __name__ == "__main__":
    queue = JobQueue()
    job_id = queue.add_job("job1", {"task": "process_data"})

    # Simulate processing
    processed_job = queue.process_next_job()  # This would typically run in a separate thread/process
    print(f"Processed job: {processed_job}")

    result = queue.get_result("job1")
    print(f"Result: {result}")