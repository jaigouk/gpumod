from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """Adds a job to the queue."""
        self._queue.append((job_id, data))
        return job_id

    def process_next_job(self, task_func):
        """
        Processes the next job in the FIFO queue using the provided task_func.
        """
        if self._queue:
            job_id, data = self._queue.popleft()
            result = task_func(data)
            self._results[job_id] = result

    def get_result(self, job_id: str) -> dict | None:
        """Returns the result of a completed job, or None if not found."""
        return self._results.get(job_id)

# Example usage:
if __name__ == "__main__":
    queue = JobQueue()

    # Define a simple task
    def dummy_task(data):
        return {"status": "completed", "processed_data": data}

    # Add job
    job_id = queue.add_job("job1", {"task": "process_data"})

    # Process the job
    queue.process_next_job(dummy_task)

    # Get result
    result = queue.get_result("job1")
    print(result)